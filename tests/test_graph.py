import logging

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.parser import ParserError
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.prompts import system_prompt
from finance_context_agent.scope import SCOPE_REPLY
from finance_context_agent.select import (
    dual_clarification,
    explicit_roles,
    heading_named,
    labels_named,
    markdown_table,
    summary_text,
)
from finance_context_agent.settings import Settings
from finance_context_agent.turn import new_turn_input, run_config
from tests.fakes import (
    FakeParser,
    FakeRanker,
    ScriptedModel,
    catalog_row,
    observation,
    page,
)

_UNCLEAR = (
    "Не понял, какую строку, лист или заголовок вы имеете в виду. Напишите ещё раз."
)


def test_a_table_follows_the_shape_of_the_records() -> None:
    table = markdown_table([{"last": "2", "first": "1"}, {"first": "3", "extra": "9"}])
    assert table == (
        "| last | first | extra |\n"
        "| --- | --- | --- |\n"
        "| 2 | 1 |  |\n"
        "|  | 3 | 9 |"
    )
    assert markdown_table([{"source_filename": "one.xlsx"}]) is None
    escaped = markdown_table([{"label": "A|B", "first": "1"}])
    assert escaped is not None
    assert "A\\|B" in escaped


def test_a_live_fact_is_named_and_a_heading_still_opens_its_children() -> None:
    ebitda = {
        "label": "EBITDA",
        "row_key": "ebitda",
        "disposition": None,
        "kind": "fact",
        "sheet": "P&L",
    }
    assert labels_named("Какой EBITDA?", [ebitda]) == [ebitda]
    header = {
        "label": "CAPEX",
        "row_key": "capex-h",
        "disposition": None,
        "kind": "abstract",
        "sheet": "Construction",
    }
    cost = {
        "label": "Construction Cost (k£)",
        "row_key": "cost",
        "disposition": None,
        "kind": "fact",
        "sheet": "Construction",
        "label_path": ["CAPEX"],
    }
    total = {
        "label": "Total Costs (k£)",
        "row_key": "total",
        "disposition": None,
        "kind": "fact",
        "sheet": "Construction",
        "label_path": ["CAPEX"],
    }
    excluded = {
        "label": "Old",
        "row_key": "old",
        "disposition": "excluded",
        "kind": "fact",
        "label_path": ["CAPEX"],
    }
    named = labels_named("Что входит в CAPEX?", [header, cost, total, excluded])
    assert [row["row_key"] for row in named] == ["cost", "total"]


def test_a_label_matches_only_as_its_own_span() -> None:
    ebitda = {"label": "EBITDA", "row_key": "ebitda", "disposition": "mapped"}
    margin = {"label": "EBITDA Margin", "row_key": "margin", "disposition": "mapped"}
    revenue = {"label": "Revenue", "row_key": "revenue", "disposition": "mapped"}
    named = labels_named("EBITDA Margin и Revenue", [ebitda, margin, revenue])
    assert {row["row_key"] for row in named} == {"margin", "revenue"}
    assert labels_named("syntax", [{"label": "tax", "disposition": "mapped"}]) == []
    short = {"label": "GP", "disposition": "mapped"}
    assert labels_named("выведи GP", [short]) == []
    assert labels_named("GP?", [short]) == [short]


def test_a_parenthetical_qualifier_keeps_the_same_attribute() -> None:
    header = {"label": "CAPEX", "row_key": "h", "disposition": "header", "kind": "abstract"}
    construction = {
        "label": "CAPEX (including SPV costs)",
        "row_key": "build",
        "disposition": "mapped",
        "sheet": "Costs",
    }
    irr = {
        "label": "CAPEX (incl. SPV costs)",
        "row_key": "irr",
        "disposition": "mapped",
        "sheet": "Returns",
    }
    rows = [
        header,
        {
            "label": "Construction Cost (k£)",
            "row_key": "section",
            "disposition": "mapped",
            "label_path": ["CAPEX"],
        },
        {
            "label": "Construction Cost (k£)",
            "row_key": "uses",
            "disposition": "mapped",
            "label_path": ["Uses"],
        },
        construction,
        irr,
        {"label": "Construction Cost (k£)", "row_key": "cost", "disposition": "mapped"},
        {"label": "Total Costs (k£)", "row_key": "total", "disposition": "mapped"},
        {"label": "EBITDA Margin", "row_key": "margin", "disposition": "mapped"},
        {"label": "Maintenance Capex", "row_key": "maint", "disposition": "mapped"},
        {"label": "Total CAPEX", "row_key": "plain", "disposition": "mapped"},
        {"label": "Old", "row_key": "x", "disposition": "excluded", "label_path": ["CAPEX"]},
        {"label": "CAPEX (hidden)", "row_key": "s", "disposition": "mapped", "hidden": True},
        {
            "label": "CAPEX (check)",
            "row_key": "c",
            "disposition": "mapped",
            "article_role": "check",
            "label_path": ["CAPEX"],
        },
        {"label": "EBITDA", "row_key": "ebitda-h", "disposition": "header", "kind": "abstract"},
        {
            "label": "Depreciation",
            "row_key": "dep",
            "disposition": "mapped",
            "label_path": ["EBITDA"],
        },
    ]
    named = labels_named("выведи мне значения CAPEX по всему интервалу", rows)
    assert [row["row_key"] for row in named] == ["section", "build", "irr"]
    project = [
        {"label": "Project IRR", "row_key": "irr-h", "disposition": "header", "kind": "abstract"},
        {
            "label": "CAPEX (incl. SPV costs)",
            "row_key": "irr",
            "disposition": "mapped",
            "sheet": "Ratios",
            "label_path": ["Project IRR"],
        },
        {
            "label": "DSCR",
            "row_key": "dscr",
            "disposition": "mapped",
            "sheet": "Ratios",
            "label_path": ["Project IRR"],
        },
        {
            "label": "CAPEX (including SPV costs)",
            "row_key": "build",
            "disposition": "mapped",
            "sheet": "Input Assumptions",
            "label_path": ["COSTS DURING CONSTRUCTION"],
        },
        header,
        {
            "label": "Construction Cost (k£)",
            "row_key": "section",
            "disposition": "mapped",
            "sheet": "Construction",
            "label_path": ["CAPEX"],
        },
    ]
    one = labels_named("Проведи анализ Project IRR CAPEX (incl. SPV costs)", project)
    assert [row["row_key"] for row in one] == ["irr"]
    without_parens = labels_named("Проведи анализ Project IRR CAPEX", project)
    assert [row["row_key"] for row in without_parens] == ["irr"]
    valued = [
        *project,
        {
            "label": "Project IRR",
            "row_key": "irr-value",
            "disposition": "mapped",
            "sheet": "Ratios",
            "label_path": ["Returns"],
        },
    ]
    exact = (
        "Проведи анализ Project IRR CAPEX (incl. SPV costs) "
        "с относительно финансовой отчетности"
    )
    assert [row["row_key"] for row in labels_named(exact, valued)] == ["irr"]
    nested = [
        *project,
        {"label": "IRR", "row_key": "irr-short", "disposition": "header", "kind": "abstract"},
        {
            "label": "Other",
            "row_key": "other",
            "disposition": "mapped",
            "sheet": "Ratios",
            "label_path": ["IRR"],
        },
        {
            "label": "Ratios",
            "row_key": "ratios-row",
            "disposition": "mapped",
            "sheet": "Cover",
        },
    ]
    assert [row["row_key"] for row in labels_named(exact, nested)] == ["irr"]
    on_sheet = labels_named("CAPEX (incl. SPV costs) на листе Ratios", nested)
    assert [row["row_key"] for row in on_sheet] == ["irr"]
    both_costs = labels_named(
        "Construction Cost",
        [
            {
                "label": "Construction Cost (k£)",
                "row_key": "on-sheet",
                "disposition": "mapped",
                "sheet": "Construction",
            },
            {
                "label": "Construction Cost (k£)",
                "row_key": "other-sheet",
                "disposition": "mapped",
                "sheet": "Uses",
            },
        ],
    )
    assert [row["row_key"] for row in both_costs] == ["on-sheet", "other-sheet"]
    pair = labels_named("Project IRR CAPEX (incl. SPV costs) и DSCR", project)
    assert [row["row_key"] for row in pair] == ["irr", "dscr"]
    sheets = [
        {
            "label": "EBITDA",
            "row_key": "ebitda-ratios",
            "disposition": "mapped",
            "sheet": "Ratios",
        },
        {
            "label": "EBITDA",
            "row_key": "ebitda-build",
            "disposition": "mapped",
            "sheet": "Construction",
        },
        {
            "label": "CAPEX",
            "row_key": "capex-ratios",
            "disposition": "mapped",
            "sheet": "Ratios",
        },
        {
            "label": "CAPEX",
            "row_key": "capex-build",
            "disposition": "mapped",
            "sheet": "Construction",
        },
    ]
    across = labels_named("EBITDA с Ratios и CAPEX с Construction", sheets)
    assert [row["row_key"] for row in across] == ["ebitda-ratios", "capex-build"]
    section_on_sheet = [
        *sheets,
        {
            "label": "Construction Cost (k£)",
            "row_key": "under-capex",
            "disposition": "mapped",
            "sheet": "Construction",
            "label_path": ["CAPEX"],
        },
    ]
    descended_across = labels_named(
        "EBITDA с Ratios и CAPEX с Construction",
        section_on_sheet,
        {"capex": "header"},
    )
    assert [row["row_key"] for row in descended_across] == [
        "ebitda-ratios",
        "capex-build",
        "under-capex",
    ]
    margin_only = labels_named(
        "EBITDA Margin",
        [
            {"label": "EBITDA", "row_key": "ebitda-h", "disposition": "header", "kind": "abstract"},
            {"label": "EBITDA Margin", "row_key": "margin", "disposition": "mapped"},
            {
                "label": "Depreciation",
                "row_key": "dep",
                "disposition": "mapped",
                "label_path": ["EBITDA"],
            },
        ],
    )
    assert [row["row_key"] for row in margin_only] == ["margin"]
    assert heading_named("Выведи мне Capex", [header]) is True
    assert heading_named("Какой показатель?", [header]) is False
    twin = {"label": "CAPEX (incl. SPV costs)", "row_key": "irr-b", "disposition": "mapped"}
    both = labels_named("CAPEX", [irr, twin])
    assert {row["row_key"] for row in both} == {"irr", "irr-b"}


def test_a_summary_section_is_a_table() -> None:
    text = summary_text(
        {
            "sections": [
                {
                    "heading": "TIME ASSUMPTIONS",
                    "rows": [
                        {
                            "label": "Concession Duration",
                            "first": "40",
                            "last": "35.5",
                            "minimum": "35.5",
                            "maximum": "40",
                            "n": "5",
                        }
                    ],
                }
            ]
        }
    )
    assert text.startswith("## TIME ASSUMPTIONS\n\n| ")
    assert "| --- |" in text
    assert "first" in text
    assert "last" in text
    assert "40" in text
    assert "35.5" in text


def _graph(
    parser: FakeParser,
    model: ScriptedModel,
    ranker: FakeRanker | None = None,
    settings: Settings | None = None,
    registry: MemoryBookRegistry | None = None,
) -> object:
    """По умолчанию все готовые книги FakeParser записаны за владельцем local:local."""
    if registry is None:
        registry = MemoryBookRegistry(
            {owner_key("local", "local"): [job["job_id"] for job in parser.jobs]}
        )
    return build_graph(
        parser,
        model,
        InMemorySaver(),
        settings or Settings(_env_file=None),
        registry=registry,
        ranker=ranker,
    )


async def _turn(graph, question: str, thread: str = "thread-1", job: str | None = "job-1"):
    await graph.ainvoke(new_turn_input(question, job), run_config(thread), durability="sync")
    return await graph.aget_state(run_config(thread))


@pytest.mark.asyncio
async def test_a_greeting_is_a_sentence() -> None:
    model = ScriptedModel().push_text("Здравствуйте. Работаю с готовыми книгами.")
    snap = await _turn(_graph(FakeParser(), model), "Здравствуйте")
    text = snap.values["draft"]
    assert text == "Здравствуйте. Работаю с готовыми книгами."
    assert "| --- |" not in text
    assert "можешь перечислить файлы" not in system_prompt()
    assert "1. Обзор" not in text
    assert snap.values["satisfactory"] is True
    assert snap.next == ()


@pytest.mark.asyncio
async def test_two_books_are_named() -> None:
    parser = FakeParser()
    parser.jobs = [
        {"job_id": "a", "source_filename": "packt-project-finance.xlsx"},
        {"job_id": "b", "source_filename": "rvi-project-finance.xlsx"},
    ]
    model = (
        ScriptedModel()
        .push_tools([{"name": "list_books", "arguments": {}}])
        .push_text("Есть packt-project-finance.xlsx и rvi-project-finance.xlsx.")
    )
    snap = await _turn(_graph(parser, model), "Какие книги есть?", job=None)
    asked = snap.values["user_question"]
    assert "1. packt-project-finance.xlsx\n2. rvi-project-finance.xlsx" in asked
    assert not model.seen


@pytest.mark.asyncio
async def test_data_quality_is_spoken() -> None:
    parser = FakeParser()
    parser.context = {
        "warnings": ["cache gap"],
        "blocks": [{"rows": [{"label": "Spare", "disposition": "excluded"}]}],
    }
    model = (
        ScriptedModel()
        .push_tools([{"name": "data_quality", "arguments": {}}])
        .push_text("В книге исключена Spare, предупреждение: cache gap.")
    )
    snap = await _turn(_graph(parser, model), "Покажи неточности")
    assert "Spare" in snap.values["draft"]
    assert "cache gap" in snap.values["draft"]
    sent = model.seen[1]["messages"][-1]["content"]
    assert "cache gap" in sent
    assert "Spare" in sent


@pytest.mark.asyncio
async def test_a_ratio_cites_both_inputs() -> None:
    parser = FakeParser()
    parser.observations[("job-1", "ebitda")] = [
        observation("ebitda", "Y5", "10", "C5", label="EBITDA"),
        observation("ebitda", "Y10", "20", "C10", label="EBITDA"),
    ]
    model = (
        ScriptedModel()
        .push_tools(
            [
                {
                    "name": "read_cells",
                    "arguments": {"row_keys": ["ebitda"], "periods": ["Y5", "Y10"]},
                }
            ]
        )
        .push_tools(
            [
                {
                    "name": "calculate",
                    "arguments": {
                        "expression": "b/a",
                        "bindings": {
                            "a": {"row_key": "ebitda", "period_id": "Y5"},
                            "b": {"row_key": "ebitda", "period_id": "Y10"},
                        },
                    },
                }
            ]
        )
        .push_text("В Y5 EBITDA 10, в Y10 EBITDA 20, отношение 2.")
    )
    snap = await _turn(_graph(parser, model), "Посчитай частное EBITDA в Y10 и EBITDA в Y5.")
    assert "2" in snap.values["draft"]
    pairs = {(item["period_id"], item["value"]) for item in snap.values["citations"]}
    assert pairs == {("Y5", "10"), ("Y10", "20")}
    assert snap.values["satisfactory"] is True


@pytest.mark.asyncio
async def test_calculate_without_a_cell_publishes_no_number() -> None:
    model = (
        ScriptedModel()
        .push_tools(
            [
                {
                    "name": "calculate",
                    "arguments": {
                        "expression": "a/b",
                        "bindings": {"a": {"row_key": "missing", "period_id": "Y1"}},
                    },
                }
            ]
        )
        .push_text("Посчитать не выходит: вход не прочитан.")
    )
    snap = await _turn(_graph(FakeParser(), model), "Посчитай отношение.")
    assert snap.values["citations"] == []
    assert "7" not in snap.values["draft"]


@pytest.mark.asyncio
async def test_a_foreign_number_is_replaced() -> None:
    model = ScriptedModel().push_text("EBITDA равен 7.").push_text("EBITDA равен 7.")
    snap = await _turn(_graph(FakeParser(), model), "Какой EBITDA?")
    assert snap.values["draft"] == "Подтверждённого числа в срезе нет."
    assert snap.values["satisfactory"] is False
    assert len(model.seen) == 2


@pytest.mark.asyncio
async def test_a_missing_scale_word_is_appended() -> None:
    parser = FakeParser()
    parser.observations[("job-1", "ebitda")] = [
        observation("ebitda", "Y5", "10", "C5", scale="k", scale_factor=1000, label="EBITDA")
    ]
    model = (
        ScriptedModel()
        .push_tools(
            [{"name": "read_cells", "arguments": {"row_keys": ["ebitda"], "periods": ["Y5"]}}]
        )
        .push_text("EBITDA в Y5 равен 10.")
    )
    snap = await _turn(_graph(parser, model), "Какой EBITDA в Y5?")
    assert "тыс." in snap.values["draft"]
    assert snap.values["satisfactory"] is True


@pytest.mark.asyncio
async def test_a_follow_up_reads_the_row_again() -> None:
    parser = FakeParser()
    parser.observations[("job-1", "ebitda")] = [
        observation("ebitda", "Y1", "0", "C1", status="zero_explicit", label="EBITDA")
    ]
    model = ScriptedModel()
    model.push_tools(
        [{"name": "read_cells", "arguments": {"row_keys": ["ebitda"], "periods": ["Y1"]}}]
    )
    model.push_text("EBITDA в Y1 равен 0.")
    graph = _graph(parser, model)
    first = await _turn(graph, "Какой EBITDA в Y1?")
    assert first.values["citations"][0]["row_key"] == "ebitda"
    model.push_tools(
        [{"name": "read_cells", "arguments": {"row_keys": ["ebitda"], "periods": ["Y1"]}}]
    )
    model.push_text("EBITDA в Y1 равен 0, потому что формула =F12*0.")
    parser.observations[("job-1", "ebitda")][0]["formula"] = {"text": "=F12*0", "precedents": []}
    second = await _turn(graph, "А почему?")
    assert parser.observation_calls[-1]["row_key"] == "ebitda"
    assert "EBITDA" in model.seen[-1]["messages"][1]["content"]
    assert second.values["citations"][0]["period_id"] == "Y1"


@pytest.mark.asyncio
async def test_arithmetic_returns_to_the_books() -> None:
    model = ScriptedModel()
    ranker = FakeRanker().push("other", {"other": 0.90, "books": 0.05})
    snap = await _turn(
        _graph(FakeParser(), model, ranker), "Расскажи 2+2", job=None
    )
    assert model.seen == []
    text = snap.values["draft"]
    assert "4" not in text
    assert "Подтверждённого числа" not in text
    assert "готовые книги" in text


@pytest.mark.asyncio
async def test_a_summary_paraphrase_reaches_the_model() -> None:
    model = ScriptedModel().push_text("Кратко: в книге есть долг.")
    snap = await _turn(_graph(FakeParser(), model), "кратко перескажи модель", job=None)
    assert model.seen
    assert "Кратко" in snap.values["draft"]
    assert "готовые книги" not in snap.values["draft"]


@pytest.mark.asyncio
async def test_a_summary_calls_book_brief() -> None:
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
    snap = await _turn(_graph(parser, model), "Сделай саммари")
    assert "Сделаю" not in snap.values["draft"]
    assert "2" in snap.values["draft"]
    assert any(step["name"] == "book_brief" for step in snap.values["steps"])
    assert "citation:none" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "code"),
    [
        pytest.param(ParserError(404, "not_found"), "not_found", id="not-found"),
        pytest.param(
            ParserError(409, "report_not_ready"), "report_not_ready", id="report-not-ready"
        ),
    ],
)
async def test_a_failed_read_does_not_hide_a_number_without_a_source(
    error: ParserError, code: str
) -> None:
    # Число из book_brief осталось в ответе без цитаты, а другое чтение упало:
    # обе причины независимы, и «нет источника» не теряется из-за сбоя соседа.
    parser = _brief_parser()
    parser.observation_errors[("job-1", "other")] = error
    model = (
        ScriptedModel()
        .push_tools([{"name": "book_brief", "arguments": {}}])
        .push_tools(
            [{"name": "read_cells", "arguments": {"row_keys": ["other"], "periods": ["Y1"]}}]
        )
        .push_text("Долг начинается с 2.")
    )
    snap = await _turn(_graph(parser, model), "что в книге")
    assert snap.values["gaps"] == [code, "citation:none"]
    assert snap.values["satisfactory"] is False


@pytest.mark.asyncio
async def test_a_failed_read_beside_a_cited_number_names_only_the_failure() -> None:
    parser = FakeParser()
    parser.observations[("job-1", "ebitda")] = [
        observation("ebitda", "Y1", "10", "C1", label="EBITDA")
    ]
    parser.observation_errors[("job-1", "other")] = ParserError(404, "not_found")
    model = (
        ScriptedModel()
        .push_tools(
            [{"name": "read_cells", "arguments": {"row_keys": ["ebitda"], "periods": ["Y1"]}}]
        )
        .push_tools(
            [{"name": "read_cells", "arguments": {"row_keys": ["other"], "periods": ["Y1"]}}]
        )
        .push_text("EBITDA в Y1 равен 10.")
    )
    snap = await _turn(_graph(parser, model), "Какой EBITDA в Y1?")
    assert snap.values["citations"]
    assert snap.values["gaps"] == ["not_found"]
    assert snap.values["satisfactory"] is False


@pytest.mark.asyncio
async def test_the_verdict_is_logged_without_the_numbers_of_the_answer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = ScriptedModel().push_text("EBITDA равен 7777.").push_text("EBITDA равен 7777.")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _turn(_graph(FakeParser(), model), "Какой EBITDA?")
    assert snap.values["satisfactory"] is False
    messages = " ".join(record.getMessage() for record in caplog.records)
    assert "check verdict satisfactory=False gaps=1 gap_kinds=number" in messages
    assert "7777" not in messages


@pytest.mark.asyncio
async def test_an_outside_turn_drops_the_gaps_of_the_replaced_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = _graph(FakeParser(), ScriptedModel())
    config = run_config("thread-outside")
    await graph.aupdate_state(
        config,
        {
            **new_turn_input("Расскажи 2+2", "job-1"),
            "draft": "Будет 4.",
            "outside": True,
            "gaps": ["missing_input:cfads"],
            "prior_context": {"confirmed": {"job_id": "job-1", "question": "Покажи Альфу"}},
        },
        as_node="model",
    )
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await graph.ainvoke(None, config, durability="sync")
    snap = await graph.aget_state(config)
    assert snap.values["draft"] == SCOPE_REPLY
    assert snap.values["citations"] == []
    assert snap.values["gaps"] == ["missing_input:cfads"]
    assert snap.values["satisfactory"] is False
    assert "check answer replaced reason=outside_with_numbers" in caplog.text
    assert snap.values["prior_context"] == {}
    assert "prior context dropped reason=outside" in caplog.text

@pytest.mark.asyncio
async def test_the_next_turn_sees_the_open_book() -> None:
    parser = FakeParser()
    parser.jobs = [
        {"job_id": "job-1", "source_filename": "packt-project-finance.xlsx"},
    ]
    model = (
        ScriptedModel()
        .push_tools(
            [{"name": "open_book", "arguments": {"filename": "packt-project-finance.xlsx"}}]
        )
        .push_text("Книга packt-project-finance.xlsx открыта.")
        .push_tools([{"name": "search_rows", "arguments": {"query": "лейбл"}}])
        .push_text("Подписи нашлись в открытой книге.")
    )
    ranker = FakeRanker()
    graph = _graph(parser, model, ranker)
    first = await _turn(graph, "открой packt-project-finance.xlsx", job=None)
    assert first.values["book_name"] == "packt-project-finance.xlsx"
    second = await _turn(graph, "какие лейблы", job=None)
    system = model.seen[-1]["messages"][0]["content"]
    assert "packt-project-finance.xlsx" in system
    assert "Книга packt-project-finance.xlsx открыта." in system
    assert "какую книгу" not in second.values["draft"].casefold()
    assert "packt-project-finance.xlsx" in ranker.calls[-1]["state"]
    assert any(step["name"] == "search_rows" for step in second.values["steps"])


@pytest.mark.asyncio
async def test_a_promise_to_list_books_names_the_files() -> None:
    parser = FakeParser()
    parser.jobs = [
        {"job_id": "a", "source_filename": "packt-project-finance.xlsx"},
        {"job_id": "b", "source_filename": "rvi-project-finance.xlsx"},
    ]
    model = (
        ScriptedModel()
        .push_text(
            "Я могу показать тебе список доступных книг. Сейчас вызову инструмент для этого."
        )
        .push_tools([{"name": "list_books", "arguments": {}}])
        .push_text("Я имею доступ к файлам packt-project-finance.xlsx и rvi-project-finance.xlsx.")
    )
    snap = await _turn(_graph(parser, model), "какие эксели есть?", job=None)
    text = snap.values["user_question"]
    assert "1. packt-project-finance.xlsx\n2. rvi-project-finance.xlsx" in text
    assert "имею доступ" not in text.casefold()
    assert "вызову" not in text.casefold()


@pytest.mark.asyncio
async def test_blank_lines_after_list_books_name_the_files() -> None:
    parser = FakeParser()
    parser.jobs = [
        {"job_id": "a", "source_filename": "packt-project-finance.xlsx"},
        {"job_id": "b", "source_filename": "rvi-project-finance.xlsx"},
    ]
    model = (
        ScriptedModel()
        .push_text("\n\n\n")
        .push_tools([{"name": "list_books", "arguments": {}}])
        .push_text("\n\n")
    )
    snap = await _turn(_graph(parser, model), "какие книги", job=None)
    text = snap.values["user_question"]
    assert text == (
        "Ваши книги. Какую открыть?\n\n"
        "1. packt-project-finance.xlsx\n"
        "2. rvi-project-finance.xlsx\n\n"
        "Напишите номер или название."
    )
    assert not text.startswith("\n")
    assert not text.endswith("\n")


@pytest.mark.asyncio
async def test_a_bare_count_is_not_published_as_the_refusal() -> None:
    model = ScriptedModel().push_text("Книг 2.").push_text("Список ещё не прочитан.")
    snap = await _turn(_graph(FakeParser(), model), "какие документы у тебя есть?", job=None)
    assert snap.values["draft"] == "Список ещё не прочитан."
    assert len(model.seen) == 2


def _brief_parser() -> FakeParser:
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
    return parser


@pytest.mark.asyncio
async def test_a_brief_read_failure_with_an_empty_code_is_not_a_success(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Парсер ответил 503 {"error": ""}: пустой код при статусе 503 всё равно сбой чтения.
    parser = _brief_parser()
    parser.error = ParserError(503, "")
    with caplog.at_level(logging.WARNING):
        snap = await _turn(_graph(parser, ScriptedModel()), "Сделай саммари")
    assert snap.values["satisfactory"] is False
    assert snap.values["gaps"] == ["brief_failed"]
    assert snap.values["draft"] == "Не удалось прочитать сводку книги."
    assert "status=503 code=-" in caplog.text


@pytest.mark.asyncio
async def test_a_brief_read_failure_with_a_code_keeps_its_reason() -> None:
    parser = _brief_parser()
    parser.error = ParserError(500, "upstream")
    snap = await _turn(_graph(parser, ScriptedModel()), "Сделай саммари")
    assert snap.values["satisfactory"] is False
    assert snap.values["gaps"] == ["upstream"]
    assert snap.values["draft"] == "Не удалось прочитать сводку книги."


@pytest.mark.asyncio
@pytest.mark.parametrize("spoken", ["book_brief{}", "book_brief()", "book_brief { }"])
async def test_a_bare_book_brief_is_executed(spoken: str) -> None:
    model = ScriptedModel().push_text(spoken).push_text("Долг начинается с 2.")
    snap = await _turn(_graph(_brief_parser(), model), "что в книге")
    assert any(step["name"] == "book_brief" for step in snap.values["steps"])
    assert "2" in snap.values["draft"]
    assert "book_brief" not in snap.values["draft"]


@pytest.mark.asyncio
@pytest.mark.parametrize("spoken", ["not_a_tool{}", "смотрю book_brief{}"])
async def test_prose_around_a_name_is_not_a_call(spoken: str) -> None:
    model = ScriptedModel().push_text(spoken)
    snap = await _turn(_graph(FakeParser(), model), "какой цвет")
    assert snap.values["draft"] == spoken
    assert len(model.seen) == 1
    assert not any(step.get("kind") == "tool" for step in snap.values["steps"])


@pytest.mark.asyncio
async def test_opening_a_book_still_asks_for_the_brief() -> None:
    parser = _brief_parser()
    parser.jobs = [{"job_id": "job-1", "source_filename": "packt-project-finance.xlsx"}]
    model = ScriptedModel().push_text("Я открываю packt-project-finance.xlsx.").push_text(
        "Долг начинается с 2."
    )
    snap = await _turn(
        _graph(parser, model),
        "дай краткое саммари packt-project-finance.xlsx",
        job=None,
    )
    assert any(step["name"] == "book_brief" for step in snap.values["steps"])
    assert "открываю" not in snap.values["draft"].casefold()
    assert model.seen[0]["tools"] == []
    reminded = model.seen[1]["messages"]
    assert any("book_brief" in str(item.get("content")) for item in reminded)


@pytest.mark.asyncio
async def test_a_second_opening_line_does_not_loop() -> None:
    parser = _brief_parser()
    parser.jobs = [{"job_id": "job-1", "source_filename": "packt-project-finance.xlsx"}]
    model = (
        ScriptedModel()
        .push_text("Я открываю packt-project-finance.xlsx.")
        .push_text("Я открываю packt-project-finance.xlsx.")
    )
    snap = await _turn(
        _graph(parser, model),
        "дай краткое саммари packt-project-finance.xlsx",
        job=None,
    )
    assert any(step.get("name") == "book_brief" for step in snap.values["steps"])
    assert "открываю" not in snap.values["draft"].casefold()
    assert len(model.seen) == 2


@pytest.mark.asyncio
async def test_the_offer_is_removed_from_a_greeting() -> None:
    model = ScriptedModel().push_text(
        "Привет! Я работаю с готовыми книгами. Чем могу помочь?"
    )
    snap = await _turn(_graph(FakeParser(), model), "привет", job=None)
    assert snap.values["draft"] == "Привет! Я работаю с готовыми книгами."
    assert not any(step.get("kind") == "tool" for step in snap.values["steps"])


@pytest.mark.asyncio
async def test_a_yes_greeting_reaches_the_model() -> None:
    model = ScriptedModel().push_text("Привет! Я работаю с готовыми книгами.")
    ranker = FakeRanker()
    snap = await _turn(
        _graph(FakeParser(), model, ranker),
        "привет",
        job=None,
    )
    assert model.seen
    assert "Привет" in snap.values["draft"]
    assert set(ranker.calls[0]["criteria"]) == {"books", "social", "other"}


@pytest.mark.asyncio
async def test_a_named_summary_follows_the_score() -> None:
    parser = _brief_parser()
    parser.jobs = [{"job_id": "job-1", "source_filename": "packt-project-finance.xlsx"}]
    model = ScriptedModel().push_text("В книге есть долг.")
    ranker = FakeRanker()
    snap = await _turn(
        _graph(parser, model, ranker),
        "дай саммари по packt-project-finance.xlsx",
        job=None,
    )
    assert any(step["name"] == "book_brief" for step in snap.values["steps"])
    assert model.seen
    assert model.seen[0]["tools"] == []
    assert "2" in snap.values["draft"]
    assert set(ranker.calls[0]["criteria"]) == {"books", "social", "other"}


@pytest.mark.asyncio
async def test_a_digit_in_the_label_stays_in_the_summary() -> None:
    parser = _brief_parser()
    parser.jobs = [{"job_id": "job-1", "source_filename": "packt-project-finance.xlsx"}]
    parser.context["blocks"][0]["rows"][0]["label"] = "FY 2024"
    model = ScriptedModel().push_text("Готово.")
    snap = await _turn(
        _graph(parser, model),
        "сделай саммари packt-project-finance.xlsx",
        job=None,
    )
    assert "FY 2024" in snap.values["draft"]
    assert "Подтверждённого числа" not in snap.values["draft"]
    assert any(
        step.get("name") == "book_brief" and step.get("rendered")
        for step in snap.values["steps"]
    )


@pytest.mark.asyncio
async def test_a_book_list_does_not_rank_before_the_tool() -> None:
    parser = FakeParser()
    parser.jobs = [
        {"job_id": "a", "source_filename": "packt-project-finance.xlsx"},
        {"job_id": "b", "source_filename": "rvi-project-finance.xlsx"},
    ]
    model = (
        ScriptedModel()
        .push_tools([{"name": "list_books", "arguments": {}}])
        .push_text("Есть packt-project-finance.xlsx и rvi-project-finance.xlsx.")
    )
    ranker = FakeRanker()
    snap = await _turn(
        _graph(parser, model, ranker),
        "Какие книги есть?",
        job=None,
    )
    assert "packt-project-finance.xlsx" in snap.values["user_question"]
    assert set(ranker.calls[0]["criteria"]) == {"books", "social", "other"}


@pytest.mark.asyncio
async def test_several_summary_files_are_named_when_the_ranker_misses() -> None:
    parser = _brief_parser()
    parser.jobs = [
        {"job_id": "a", "source_filename": "packt-project-finance.xlsx"},
        {"job_id": "b", "source_filename": "rvi-project-finance.xlsx"},
    ]
    model = ScriptedModel().push_text("Вот саммари.")
    ranker = FakeRanker()
    snap = await _turn(
        _graph(parser, model, ranker),
        "саммари project-finance.xlsx",
        job=None,
    )
    assert model.seen == []
    assert snap.values["draft"] == "packt-project-finance.xlsx, rvi-project-finance.xlsx"
    assert list(ranker.calls[-1]["criteria"]) == [
        "packt-project-finance.xlsx",
        "rvi-project-finance.xlsx",
    ]
    assert not any(step.get("name") == "book_brief" for step in snap.values["steps"])


@pytest.mark.asyncio
async def test_a_scope_ranker_error_does_not_guess_between_files() -> None:
    parser = _brief_parser()
    parser.jobs = [
        {"job_id": "a", "source_filename": "packt-project-finance.xlsx"},
        {"job_id": "b", "source_filename": "rvi-project-finance.xlsx"},
    ]
    model = ScriptedModel()
    ranker = FakeRanker().fail()
    snap = await _turn(
        _graph(parser, model, ranker),
        "саммари project-finance.xlsx",
        job=None,
    )
    assert model.seen == []
    assert snap.values["gaps"] == ["clm_unavailable:scope"]


def _two_rows() -> FakeParser:
    parser = FakeParser()
    question = "Какой показатель?"
    rows = [catalog_row("debt", "Debt"), catalog_row("ebitda", "EBITDA")]
    parser.rows["job-1"] = rows
    parser.pages[("job-1", question.casefold())] = page(rows)
    parser.observations[("job-1", "ebitda")] = [
        observation("ebitda", "Y1", "10", "C1", label="EBITDA")
    ]
    parser.observations[("job-1", "debt")] = [observation("debt", "Y1", "3", "C2", label="Debt")]
    return parser


@pytest.mark.asyncio
async def test_a_leading_row_is_read_without_the_ranker() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [catalog_row("ebitda", "EBITDA")]
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "Y1"}]}]
    parser.observations[("job-1", "ebitda")] = [
        observation("ebitda", "Y1", "10", "C1", label="EBITDA", normalized="1000")
    ]
    model = ScriptedModel()
    ranker = FakeRanker()
    snap = await _turn(
        _graph(parser, model, ranker),
        "Какой EBITDA?",
    )
    assert any(step["name"] == "read_cells" for step in snap.values["steps"])
    assert parser.observation_calls[-1]["row_key"] == "ebitda"
    assert parser.observation_calls[-1]["period_ids"] == ["Y1"]
    draft = snap.values["draft"]
    assert "| sheet | section | label | period_id | value | formula | sources |" in (
        draft.splitlines()
    )
    assert "10" in draft
    assert "1000" not in draft
    assert "normalized_value" not in draft
    assert "value_status" not in draft
    assert "cached" not in draft
    assert model.seen == []
    assert set(ranker.calls[0]["criteria"]) == {"books", "social", "other"}
    assert len(ranker.calls) == 3


@pytest.mark.asyncio
async def test_a_question_without_a_catalog_label_stays_with_the_model() -> None:
    parser = _two_rows()
    model = ScriptedModel().push_text("Смотрю открытую книгу.")
    ranker = FakeRanker()
    snap = await _turn(
        _graph(parser, model, ranker),
        "Какой показатель?",
    )
    assert parser.observation_calls == []
    assert parser.catalog_calls == []
    assert set(ranker.calls[0]["criteria"]) == {"books", "social", "other"}
    assert len(ranker.calls) == 1
    assert snap.values["draft"] == _UNCLEAR


@pytest.mark.asyncio
async def test_a_missed_row_is_asked_without_a_number() -> None:
    parser = _two_rows()
    model = ScriptedModel().push_text("Смотрю открытую книгу.")
    ranker = FakeRanker()
    snap = await _turn(
        _graph(parser, model, ranker),
        "Какой показатель?",
    )
    assert parser.observation_calls == []
    assert parser.catalog_calls == []
    assert snap.values["draft"] == _UNCLEAR


@pytest.mark.asyncio
async def test_a_ranker_error_on_a_row_asks_which_label() -> None:
    parser = _two_rows()
    model = ScriptedModel().push_text("Смотрю открытую книгу.")
    ranker = FakeRanker()
    snap = await _turn(
        _graph(parser, model, ranker),
        "Какой показатель?",
    )
    assert parser.observation_calls == []
    assert snap.values["draft"] == _UNCLEAR


@pytest.mark.asyncio
async def test_calculate_follows_the_read_row() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [catalog_row("ebitda", "EBITDA")]
    parser.axes = [
        {"id": "forecast", "periods": [{"period_key": "Y5"}, {"period_key": "Y10"}]}
    ]
    parser.observations[("job-1", "ebitda")] = [
        observation("ebitda", "Y5", "10", "C5", label="EBITDA"),
        observation("ebitda", "Y10", "20", "C10", label="EBITDA"),
    ]
    model = ScriptedModel()
    snap = await _turn(
        _graph(parser, model, FakeRanker()),
        "Посчитай EBITDA.",
    )
    assert [step["name"] for step in snap.values["steps"] if step["kind"] == "tool"] == [
        "read_cells"
    ]
    assert "10" in snap.values["draft"]
    assert "20" in snap.values["draft"]
    assert "| --- |" in snap.values["draft"]


@pytest.mark.asyncio
async def test_a_named_label_reads_every_period_without_the_model() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        catalog_row("ebitda", "EBITDA"),
        catalog_row("margin", "EBITDA Margin"),
    ]
    parser.axes = [
        {"id": "forecast", "periods": [{"period_key": "Y1"}, {"period_key": "Y2"}]}
    ]
    parser.observations[("job-1", "ebitda")] = [
        observation("ebitda", "Y1", "10", "C1", label="EBITDA"),
        observation("ebitda", "Y2", "12", "C2", label="EBITDA"),
    ]
    model = ScriptedModel().push_text("Не удалось получить ответ.")
    ranker = FakeRanker()
    snap = await _turn(
        _graph(parser, model, ranker),
        "выведи по годам мне EBITDA",
    )
    assert parser.observation_calls[-1]["row_key"] == "ebitda"
    assert parser.observation_calls[-1]["period_ids"] == ["Y1", "Y2"]
    assert "10" in snap.values["draft"]
    assert "12" in snap.values["draft"]
    assert "| --- |" in snap.values["draft"]
    assert model.seen == []
    assert snap.values["draft"] != "Не удалось получить ответ."
    assert "Подтверждённого числа" not in snap.values["draft"]
    assert set(ranker.calls[0]["criteria"]) == {"books", "social", "other"}


@pytest.mark.asyncio
@pytest.mark.parametrize("values", [("701", "802", "701"), ("802", "701", "802")])
async def test_conflicting_period_is_not_a_value_even_if_repeated(values, caplog) -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [catalog_row("rev", "Выручка")]
    parser.axes = _forecast("2023", "2024")
    parser.observations["job-1", "rev"] = [
        observation("rev", "2023", values[0], "C1"),
        observation("rev", "2023", values[1], "D1"),
        observation("rev", "2023", values[2], "E1"),
        observation("rev", "2024", "903", "F1"),
    ]
    snap = await _turn(_graph(parser, ScriptedModel(), FakeRanker()), "Выручка по годам")
    text = snap.values["draft"]
    assert "2023" in text and "разные значения" in text
    assert "903" in text and "701" not in text and "802" not in text
    assert "period_conflict:rev:2023" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert any(r.levelno == logging.WARNING and "period=2023" in r.message for r in caplog.records)
    assert len(parser.observation_calls) == 1


@pytest.mark.asyncio
async def test_the_only_period_with_conflicting_normalized_values_is_refused() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [catalog_row("rev", "Выручка")]
    parser.axes = _forecast("2023")
    parser.observations["job-1", "rev"] = [
        observation("rev", "2023", "17", "C1", normalized="17000"),
        observation("rev", "2023", "17", "D1", normalized="17"),
    ]
    snap = await _turn(_graph(parser, ScriptedModel(), FakeRanker()), "Выручка за 2023")
    assert "period_conflict:rev:2023" in snap.values["gaps"]
    assert "разные значения" in snap.values["draft"]
    assert "| 17 |" not in snap.values["draft"]
    assert not snap.values["evidence"]


@pytest.mark.asyncio
async def test_a_cut_observation_page_cannot_confirm_the_complete_row() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [catalog_row("rev", "Выручка")]
    parser.axes = _forecast("2023")
    parser.observations["job-1", "rev"] = [observation("rev", "2023", "17", "C1")]
    parser.force_truncated = True
    snap = await _turn(_graph(parser, ScriptedModel(), FakeRanker()), "Выручка за 2023")
    assert "Показана только часть интервала." in snap.values["draft"]
    assert "row_truncated:rev" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


@pytest.mark.asyncio
async def test_equal_period_values_collapse_and_unlabelled_direct_inputs_keep_addresses() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [catalog_row("rev", "Выручка")]
    parser.axes = _forecast("2023")
    refs = [
        {"label": " ", "cell": "Inputs!C7", "depth": 1},
        {"cell": "Other!C7"},
        {"label": "Итого", "cell": "Inputs!D8"},
        {"cell": "Inputs!E9", "depth": 2},
    ]
    parser.observations["job-1", "rev"] = [
        observation("rev", "2023", "", "C1", status="zero_explicit", precedents=refs),
        observation("rev", "2023", "0.00", "D1", precedents=refs),
    ]
    snap = await _turn(_graph(parser, ScriptedModel(), FakeRanker()), "Выручка за 2023")
    text = snap.values["draft"]
    assert text.count("| 2023 |") == 1 and "| 0 |" in text
    assert "Inputs!C7, Other!C7, Итого D8" in text and "E9" not in text
    assert snap.values["gaps"] == []


@pytest.mark.asyncio
async def test_a_question_without_the_label_does_not_read_cells() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [catalog_row("traffic", "Traffic Evolution")]
    model = ScriptedModel().push_text("Уточните строку.")
    snap = await _turn(
        _graph(parser, model, FakeRanker()),
        "значения за все года",
    )
    assert parser.observation_calls == []
    assert parser.catalog_calls == []
    assert snap.values["draft"] == _UNCLEAR


def _heading(key: str, label: str) -> dict:
    row = catalog_row(key, label, kind="abstract")
    row["disposition"] = "header"
    return row


def _forecast(*keys: str) -> list[dict]:
    return [{"id": "forecast", "periods": [{"period_key": key} for key in keys]}]


@pytest.mark.asyncio
async def test_a_header_and_label_do_not_read_other_capex() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        _heading("capex-h", "CAPEX"),
        _heading("irr-h", "Project IRR"),
        catalog_row(
            "build",
            "CAPEX (including SPV costs)",
            sheet="Input Assumptions",
            label_path=["COSTS DURING CONSTRUCTION"],
        ),
        catalog_row(
            "irr",
            "CAPEX (incl. SPV costs)",
            sheet="Ratios",
            label_path=["Project IRR"],
            axis=["Ratios!r3"],
        ),
        catalog_row(
            "cost",
            "Construction Cost (k£)",
            sheet="Construction",
            label_path=["CAPEX"],
        ),
        catalog_row(
            "total",
            "Total Costs (k£)",
            sheet="Construction",
            label_path=["CAPEX"],
        ),
        catalog_row(
            "dscr",
            "DSCR",
            sheet="Ratios",
            label_path=["Project IRR"],
        ),
        catalog_row(
            "irr-value",
            "Project IRR",
            sheet="Ratios",
            label_path=["Returns"],
        ),
        catalog_row("other", "Other", sheet="Ratios", label_path=["IRR"]),
    ]
    parser.axes = [{"id": "Ratios!r3", "periods": [{"period_key": "Y1"}, {"period_key": "Y2"}]}]
    parser.observations[("job-1", "irr")] = [
        observation("irr", "Y1", "-75000", "B1", label="CAPEX (incl. SPV costs)")
    ]
    ranker = FakeRanker().push("books", {"books": 0.9, "other": 0.05})
    model = ScriptedModel()
    snap = await _turn(
        _graph(parser, model, ranker),
        "Выведи Project IRR CAPEX (incl. SPV costs)",
    )
    assert [call["row_key"] for call in parser.observation_calls] == ["irr"]
    assert model.seen == []
    draft = snap.values["draft"]
    assert "CAPEX (incl. SPV costs)" in draft
    assert "-75000" in draft
    header = "| sheet | section | label | period_id | value | formula | sources |"
    assert draft.splitlines().count(header) == 1
    assert "готовыми книгами" not in draft
    assert "divided" not in draft
    assert "CAPEX (including SPV costs)" not in draft
    assert "Construction Cost" not in draft
    assert "DSCR" not in draft


@pytest.mark.asyncio
async def test_a_named_label_does_not_open_its_section() -> None:
    parser = FakeParser()
    heading = _heading("irr-h", "Project IRR")
    heading["sheet"] = "Ratios"
    fact = catalog_row(
        "irr",
        "Project IRR",
        sheet="Ratios",
        label_path=["Project IRR"],
        axis=["Ratios!r3"],
        kind="fact",
    )
    fact["disposition"] = None
    parser.rows["job-1"] = [
        heading,
        fact,
        catalog_row("dscr", "DSCR", sheet="Ratios", label_path=["Project IRR"]),
    ]
    parser.axes = [{"id": "Ratios!r3", "periods": [{"period_key": "Y1"}]}]
    parser.observations[("job-1", "irr")] = [
        observation("irr", "Y1", "", "E19", status="empty", label="Project IRR")
    ]
    parser.observations[("job-1", "dscr")] = [
        observation("dscr", "Y1", "1.2", "E8", label="DSCR")
    ]
    parser.context = {
        "blocks": [
            {
                "rows": [
                    {
                        "row_key": "irr",
                        "label": "Project IRR",
                        "cells": [
                            {"role": "unit", "cached_value": "%"},
                            {"role": "value", "cached_value": "0.17974705561048743"},
                        ],
                    }
                ]
            }
        ]
    }
    model = ScriptedModel()
    ranker = FakeRanker().push("books", {"books": 0.9, "other": 0.05})
    snap = await _turn(
        _graph(parser, model, ranker),
        "выведи из листа Ratios Project IRR лейбл Project IRR",
    )
    assert [call["row_key"] for call in parser.observation_calls] == ["irr"]
    draft = snap.values["draft"]
    header = "| sheet | section | label | period_id | value | formula | sources |"
    assert header in draft.splitlines()
    assert "17.97%" in draft
    assert "Project IRR —" not in draft
    assert "DSCR" not in draft
    assert "1.2" not in draft
    assert model.seen == []


def _project_irr_parser() -> FakeParser:
    parser = FakeParser()
    heading = _heading("irr-h", "Project IRR")
    heading["sheet"] = "Ratios"
    fact = catalog_row(
        "irr",
        "Project IRR",
        sheet="Ratios",
        label_path=["Project IRR"],
        axis=["Ratios!r3"],
        kind="fact",
    )
    fact["disposition"] = None
    parser.rows["job-1"] = [
        heading,
        fact,
        catalog_row(
            "dscr",
            "DSCR",
            sheet="Ratios",
            label_path=["Project IRR"],
            axis=["Ratios!r3"],
        ),
    ]
    parser.axes = [{"id": "Ratios!r3", "periods": [{"period_key": "Y1"}]}]
    parser.observations[("job-1", "irr")] = [
        observation("irr", "Y1", "", "E19", status="empty", label="Project IRR")
    ]
    parser.observations[("job-1", "dscr")] = [
        observation("dscr", "Y1", "1.2", "E8", label="DSCR")
    ]
    parser.context = {
        "blocks": [
            {
                "rows": [
                    {
                        "row_key": "irr",
                        "label": "Project IRR",
                        "sheet": "Ratios",
                        "cells": [
                            {"role": "unit", "cached_value": "%"},
                            {"role": "value", "cached_value": "0.17974705561048743"},
                        ],
                    }
                ]
            }
        ]
    }
    return parser


_VALUE_HEADER = "| sheet | section | label | period_id | value | formula | sources |"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "question",
    [
        "выведи хедер Project IRR",
        "выведи раздел Project IRR",
        "Что в разделе Project IRR?",
    ],
)
async def test_a_named_section_reads_children_and_the_scalar(question: str) -> None:
    parser = _project_irr_parser()
    model = ScriptedModel()
    ranker = FakeRanker().push("books", {"books": 0.9, "other": 0.05})
    snap = await _turn(_graph(parser, model, ranker), question)
    assert {call["row_key"] for call in parser.observation_calls} == {"irr", "dscr"}
    draft = snap.values["draft"]
    assert draft.splitlines().count(_VALUE_HEADER) == 2
    assert "1.2" in draft
    assert "17.97%" in draft
    assert "Project IRR —" not in draft
    assert "Напишите" not in draft
    assert model.seen == []


@pytest.mark.asyncio
async def test_an_unnamed_dual_asks_before_any_read() -> None:
    parser = _project_irr_parser()
    model = ScriptedModel()
    ranker = FakeRanker().push("books", {"books": 0.9, "other": 0.05})
    snap = await _turn(
        _graph(parser, model, ranker),
        "выведи из листа Ratios Project IRR",
    )
    draft = snap.values["user_question"]
    assert parser.observation_calls == []
    assert parser.context_calls == []
    assert model.seen == []
    assert "лейбл Project IRR" in draft
    assert "хедер Project IRR" in draft
    assert "на листе Ratios" in draft
    assert "не нашёл" not in draft
    assert "цикл" not in draft
    assert _VALUE_HEADER not in draft
    assert snap.values["gaps"] == ["choice:phrase_role"]


def _dual(label: str, *, sheet: str = "Ratios", path: list[str] | None = None) -> list[dict]:
    heading = _heading(f"{label}-h", label, sheet=sheet)
    fact = _live_fact(label.casefold().replace(" ", "-"), label, sheet=sheet, label_path=path or [])
    return [heading, fact]


def test_an_unrelated_longer_label_does_not_hide_a_dual() -> None:
    rows = [
        *_dual("Tax", sheet="P&L", path=["Tax"]),
        _live_fact("rate", "Tax rate", sheet="P&L", label_path=["Tax"]),
        _live_fact("growth", "Revenue growth", sheet="P&L", label_path=["Revenue"]),
    ]
    text = dual_clarification("выведи Tax и Revenue growth", rows)
    assert "лейбл Tax" in text
    assert "хедер Tax" in text
    assert "не нашёл" not in text


def test_two_duals_beside_another_row_still_ask() -> None:
    rows = [
        *_dual("Tax", sheet="P&L", path=["Tax"]),
        _live_fact("rate", "Tax rate", sheet="P&L", label_path=["Tax"]),
        *_dual("Margin", sheet="P&L", path=["Margin"]),
        _live_fact("growth", "Revenue growth", sheet="P&L", label_path=["Revenue"]),
    ]
    text = dual_clarification("сравни Tax, Margin и Revenue growth", rows)
    assert "лейбл Tax" in text
    assert "лейбл Margin" in text
    assert "хедер Margin" in text


def test_a_standalone_dual_beside_a_longer_name_still_asks() -> None:
    rows = [
        *_dual("Project IRR"),
        _live_fact("levered", "Project IRR levered", label_path=["Project IRR"]),
        _live_fact("dscr", "DSCR", label_path=["Project IRR"]),
    ]
    text = dual_clarification("выведи Project IRR и Project IRR levered", rows)
    assert "лейбл Project IRR" in text
    assert "хедер Project IRR" in text


def test_a_longer_name_that_replaces_the_dual_does_not_ask() -> None:
    rows = [
        *_dual("Project IRR"),
        _live_fact("levered", "Project IRR levered", label_path=["Project IRR"]),
        _live_fact("dscr", "DSCR", label_path=["Project IRR"]),
    ]
    assert dual_clarification("выведи Project IRR levered", rows) == ""


def test_a_different_longer_row_does_not_ask_about_project_irr() -> None:
    rows = [
        _heading("irr-h", "Project IRR"),
        catalog_row(
            "irr",
            "CAPEX (incl. SPV costs)",
            sheet="Ratios",
            label_path=["Project IRR"],
        ),
        catalog_row("dscr", "DSCR", sheet="Ratios", label_path=["Project IRR"]),
        catalog_row("irr-value", "Project IRR", sheet="Ratios", label_path=["Returns"]),
    ]
    assert dual_clarification("Выведи Project IRR CAPEX (incl. SPV costs)", rows) == ""


def test_a_comma_does_not_give_the_previous_name_the_next_role() -> None:
    rows = [*_dual("Project IRR"), _live_fact("dscr", "DSCR", label_path=["Project IRR"])]
    assert explicit_roles("выведи Project IRR, лейбл DSCR", rows) == {}
    text = dual_clarification("выведи Project IRR, лейбл DSCR", rows)
    assert "лейбл Project IRR" in text
    assert "хедер Project IRR" in text
    assert explicit_roles("выведи Project IRR лейбл DSCR", rows) == {"project irr": "label"}
    assert dual_clarification("выведи Project IRR лейбл DSCR", rows) == ""
    assert explicit_roles("лейбл: Project IRR", rows) == {"project irr": "label"}
    assert explicit_roles("хедер: Project IRR", rows) == {"project irr": "header"}


def test_a_role_word_after_a_comma_keeps_the_header() -> None:
    rows = [*_dual("Project IRR"), _live_fact("dscr", "DSCR", label_path=["Project IRR"])]
    assert explicit_roles("выведи хедер Project IRR, лейбл DSCR", rows) == {"project irr": "header"}
    assert dual_clarification("выведи хедер Project IRR, лейбл DSCR", rows) == ""
    assert explicit_roles("раздел Project IRR, подпись DSCR", rows) == {"project irr": "header"}
    assert dual_clarification("раздел Project IRR, подпись DSCR", rows) == ""


def test_the_clarification_sheet_comes_from_the_dual_rows() -> None:
    rows = [
        *_dual("Project IRR", sheet="Ratios"),
        _live_fact("price", "Price", sheet="Input"),
    ]
    text = dual_clarification("сравни Project IRR и лист Input", rows)
    assert "на листе Ratios" in text
    assert "на листе Input" not in text
    split = [
        _heading("irr-h", "Project IRR", sheet="Ratios"),
        _live_fact("irr", "Project IRR", sheet="Input"),
    ]
    assert "на листе" not in dual_clarification("выведи Project IRR", split)


@pytest.mark.asyncio
async def test_a_comma_before_another_label_asks_instead_of_reading() -> None:
    parser = _project_irr_parser()
    model = ScriptedModel()
    ranker = FakeRanker().push("books", {"books": 0.9, "other": 0.05})
    snap = await _turn(_graph(parser, model, ranker), "выведи Project IRR, лейбл DSCR")
    draft = snap.values["user_question"]
    assert parser.observation_calls == []
    assert parser.context_calls == []
    assert model.seen == []
    assert "лейбл Project IRR" in draft
    assert "хедер Project IRR" in draft
    assert "не нашёл" not in draft
    assert _VALUE_HEADER not in draft


@pytest.mark.asyncio
async def test_a_header_before_a_comma_still_reads_the_section() -> None:
    parser = _project_irr_parser()
    model = ScriptedModel()
    ranker = FakeRanker().push("books", {"books": 0.9, "other": 0.05})
    snap = await _turn(_graph(parser, model, ranker), "выведи хедер Project IRR, лейбл DSCR")
    draft = snap.values["draft"]
    assert {call["row_key"] for call in parser.observation_calls} == {"irr", "dscr"}
    assert "1.2" in draft
    assert "17.97%" in draft
    assert "Напишите" not in draft
    assert model.seen == []


@pytest.mark.asyncio
async def test_a_section_without_other_children_still_reads_the_fact() -> None:
    parser = FakeParser()
    heading = _heading("growth-h", "Темп роста выручки")
    heading["sheet"] = "Предпосылки"
    fact = catalog_row(
        "growth",
        "Темп роста выручки",
        sheet="Предпосылки",
        label_path=["УПРОЩЕННО"],
        axis=["Pred!r93"],
        kind="fact",
    )
    fact["disposition"] = None
    parser.rows["job-1"] = [heading, fact]
    parser.axes = [{"id": "Pred!r93", "periods": [{"period_key": "Y1"}]}]
    parser.observations[("job-1", "growth")] = [
        observation("growth", "Y1", "", "E93", status="empty", label="Темп роста выручки")
    ]
    parser.context = {
        "blocks": [
            {
                "rows": [
                    {
                        "row_key": "growth",
                        "label": "Темп роста выручки",
                        "sheet": "Предпосылки",
                        "cells": [
                            {"role": "unit", "cached_value": "%"},
                            {"role": "value", "cached_value": "0.05"},
                        ],
                    }
                ]
            }
        ]
    }
    model = ScriptedModel()
    ranker = FakeRanker().push("books", {"books": 0.9, "other": 0.05})
    snap = await _turn(
        _graph(parser, model, ranker),
        "Что в разделе Темп роста выручки?",
    )
    draft = snap.values["draft"]
    assert [call["row_key"] for call in parser.observation_calls] == ["growth"]
    assert _VALUE_HEADER in draft.splitlines()
    assert "5%" in draft
    assert "Напишите" not in draft
    assert "Темп роста выручки —" not in draft
    assert model.seen == []


@pytest.mark.asyncio
async def test_capex_on_every_sheet_is_one_long_table() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        _heading("capex", "CAPEX"),
        catalog_row("cost", "Construction Cost (k£)", sheet="Construction", label_path=["CAPEX"]),
        catalog_row("total", "Total Costs (k£)", sheet="Construction", label_path=["CAPEX"]),
        catalog_row(
            "uses",
            "Construction Cost (k£)",
            sheet="Construction",
            label_path=["Uses"],
        ),
        catalog_row(
            "build",
            "CAPEX (including SPV costs)",
            sheet="Costs",
            label_path=["COSTS DURING CONSTRUCTION"],
        ),
        catalog_row(
            "irr",
            "CAPEX (incl. SPV costs)",
            sheet="Returns",
            label_path=["Project IRR"],
        ),
    ]
    parser.axes = _forecast("Y1", "Y2")
    parser.observations[("job-1", "cost")] = [
        observation("cost", "Y1", "75000", "C6", label="Construction Cost (k£)")
    ]
    parser.observations[("job-1", "total")] = [
        observation("total", "Y1", "75000", "C8", label="Total Costs (k£)")
    ]
    parser.observations[("job-1", "build")] = [
        observation("build", "Y1", "10", "C1", label="CAPEX (including SPV costs)"),
        observation("build", "Y2", "12", "C2", label="CAPEX (including SPV costs)"),
    ]
    parser.observations[("job-1", "irr")] = [
        observation("irr", "Y1", "3", "C3", label="CAPEX (incl. SPV costs)"),
        observation("irr", "Y2", "4", "C4", label="CAPEX (incl. SPV costs)"),
    ]
    model = ScriptedModel()
    ranker = FakeRanker().push("books", {"books": 0.9, "other": 0.05})
    snap = await _turn(
        _graph(parser, model, ranker),
        "выведи мне значения CAPEX по всему интервалу",
    )
    draft = snap.values["draft"]
    assert [call["row_key"] for call in parser.observation_calls] == [
        "cost",
        "total",
        "build",
        "irr",
    ]
    assert [call["period_ids"] for call in parser.observation_calls] == [
        ["Y1", "Y2"],
        ["Y1", "Y2"],
        ["Y1", "Y2"],
        ["Y1", "Y2"],
    ]
    assert "| sheet | section | label | period_id | value | formula | sources |" in (
        draft.splitlines()
    )
    assert "| --- |" in draft
    assert "Construction" in draft.splitlines()
    assert "CAPEX / Construction Cost (k£)" in draft.splitlines()
    assert "CAPEX / Total Costs (k£)" in draft.splitlines()
    assert "75000" in draft
    assert "CAPEX (including SPV costs)" in draft
    assert "CAPEX (incl. SPV costs)" in draft
    assert "10" in draft
    assert "3" in draft
    assert "Какая строка" not in draft
    assert "Uses" not in draft
    assert "Я выведу тебе" not in draft
    assert model.seen == []
    assert set(ranker.calls[0]["criteria"]) == {"books", "social", "other"}
    assert all(set(call["criteria"]) != {"header", "label"} for call in ranker.calls)
    assert "Подтверждённого числа" not in draft


@pytest.mark.asyncio
async def test_an_empty_series_does_not_read_unrelated_children() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        catalog_row("capex", "CAPEX"),
        catalog_row("maint", "Maintenance Capex", label_path=["CAPEX"]),
        catalog_row("growth", "Growth Capex", label_path=["CAPEX"]),
    ]
    parser.axes = _forecast("Y1", "Y2")
    parser.observations[("job-1", "capex")] = [
        observation("capex", "Y1", "", "C1", status="not_applicable", label="CAPEX"),
        observation("capex", "Y2", "", "C2", status="empty", label="CAPEX"),
    ]
    snap = await _turn(
        _graph(parser, ScriptedModel(), FakeRanker()),
        "Выведи мне Capex",
    )
    draft = snap.values["draft"]
    assert [call["row_key"] for call in parser.observation_calls] == [
        "capex",
        "maint",
        "growth",
    ]
    assert "ячейки пусты: это не ноль" in draft
    assert "значение неприменимо" in draft
    # Значений не дали: ответ не удовлетворительный, причина названа.
    assert snap.values["gaps"] == ["row_empty"]
    assert snap.values["satisfactory"] is False
    assert "Maintenance Capex" not in draft
    assert "not_applicable" not in draft
    assert "| --- |" not in draft


@pytest.mark.asyncio
async def test_a_heading_without_children_is_not_read() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [_heading("capex", "CAPEX")]
    parser.axes = _forecast("Y1", "Y2", "Y3")
    model = ScriptedModel().push_text("Show me Capex")
    snap = await _turn(
        _graph(parser, model, FakeRanker()),
        "Выведи мне Capex",
    )
    assert parser.observation_calls == []
    assert snap.values["draft"] == _UNCLEAR
    assert model.seen[-1]["tools"] == []


@pytest.mark.asyncio
async def test_a_long_axis_is_cut_per_row_and_says_so() -> None:
    parser = FakeParser()
    keys = [f"Y{index}" for index in range(1, 31)]
    parser.rows["job-1"] = [
        catalog_row("build", "CAPEX (including SPV costs)", sheet="Costs", label_path=["Build"]),
        catalog_row("irr", "CAPEX (incl. SPV costs)", sheet="Returns", label_path=["IRR"]),
    ]
    parser.axes = _forecast(*keys)
    parser.observations[("job-1", "build")] = [
        observation("build", "Y1", "10", "C1"),
        observation("build", "Y25", "99", "C25"),
    ]
    parser.observations[("job-1", "irr")] = [observation("irr", "Y1", "3", "C3")]
    snap = await _turn(
        _graph(parser, ScriptedModel(), FakeRanker()),
        "выведи мне значения CAPEX по всему интервалу",
    )
    draft = snap.values["draft"]
    lengths = [len(call["period_ids"]) for call in parser.observation_calls]
    limits = [call["limit"] for call in parser.observation_calls]
    asked = {period for call in parser.observation_calls for period in call["period_ids"]}
    header = "| sheet | section | label | period_id | value | formula | sources |"
    assert lengths == [30, 30]
    assert limits == [48, 48]
    assert "Y25" in asked
    assert "99" in draft
    assert "10" in draft
    assert "Показана только часть интервала." not in draft
    assert draft.splitlines().count(header) == 2
    assert "Costs" in draft.splitlines()
    assert "Build / CAPEX (including SPV costs)" in draft.splitlines()
    assert "Returns" in draft.splitlines()
    assert "IRR / CAPEX (incl. SPV costs)" in draft.splitlines()
    assert "Подтверждённого числа" not in draft


@pytest.mark.asyncio
async def test_an_axis_longer_than_the_tool_cap_is_read_whole() -> None:
    parser = FakeParser()
    keys = [f"Y{index}" for index in range(1, 61)]
    parser.rows["job-1"] = [
        catalog_row("capex", "CAPEX", sheet="Ratios", label_path=["Project IRR"])
    ]
    parser.axes = _forecast(*keys)
    parser.observations[("job-1", "capex")] = [observation("capex", "Y60", "77", "C60")]
    snap = await _turn(
        _graph(parser, ScriptedModel(), FakeRanker()),
        "выведи мне capex",
    )
    draft = snap.values["draft"]
    call = parser.observation_calls
    assert [item["period_ids"] for item in call] == [keys[:48], keys[48:]]
    assert [item["limit"] for item in call] == [48, 48]
    assert "Y60" in draft
    assert "77" in draft
    assert "Показана только часть интервала." not in draft
    assert "| sheet | section | label | period_id | value | formula | sources |" in (
        draft.splitlines()
    )


@pytest.mark.asyncio
async def test_a_year_inside_the_label_stays_in_the_table() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        catalog_row("dated", "CAPEX (2024)", sheet="Costs", label_path=["Build"]),
        catalog_row("irr", "CAPEX (incl. SPV costs)", sheet="Returns", label_path=["IRR"]),
    ]
    parser.axes = _forecast("Y1")
    parser.observations[("job-1", "dated")] = [observation("dated", "Y1", "10", "C1")]
    parser.observations[("job-1", "irr")] = [observation("irr", "Y1", "12", "C2")]
    snap = await _turn(
        _graph(parser, ScriptedModel(), FakeRanker()),
        "Выведи мне Capex",
    )
    draft = snap.values["draft"]
    assert "2024" in draft
    assert "10" in draft
    assert "12" in draft
    assert "Подтверждённого числа" not in draft


@pytest.mark.asyncio
async def test_a_row_without_an_axis_keeps_its_own_periods() -> None:
    parser = FakeParser()
    assumptions = catalog_row(
        "build",
        "CAPEX (including SPV costs)",
        sheet="Input Assumptions",
        label_path=["COSTS DURING CONSTRUCTION"],
    )
    assumptions["axis_ids"] = []
    ratios = catalog_row(
        "irr",
        "CAPEX (incl. SPV costs)",
        sheet="Ratios",
        label_path=["Project IRR"],
        axis=["Ratios!r3"],
    )
    parser.rows["job-1"] = [
        _heading("capex-h", "CAPEX"),
        _heading("irr-h", "Project IRR"),
        assumptions,
        ratios,
    ]
    parser.axes = [
        {
            "id": "Ratios!r3",
            "periods": [{"period_key": f"Y{index}"} for index in range(1, 41)],
        }
    ]
    parser.observations[("job-1", "build")] = [
        observation("build", "value", "300000000", "A1"),
        observation("build", "base-case", "300000000", "A2"),
        observation("build", "scenario-2", "11", "A3"),
        observation("build", "gearing", "22", "A4"),
        observation("build", "scenario-4", "44", "A5"),
    ]
    parser.observations[("job-1", "irr")] = [
        observation(
            "irr",
            "Y1",
            "-75000",
            "B1",
            normalized="-75000000",
            scale_factor=1000,
        ),
        observation("irr", "Y3", "", "B3", status="zero_explicit"),
    ]
    graph = _graph(parser, ScriptedModel(), FakeRanker())
    for question, thread in (
        ("выведи мне capex", "show-capex"),
        ("какой CAPEX есть?", "which-capex"),
    ):
        snap = await _turn(graph, question, thread=thread)
        draft = snap.values["draft"]
        assert "| sheet | section | label | period_id | value | formula | sources |" in (
            draft.splitlines()
        )
        assert draft.splitlines().count(
            "| sheet | section | label | period_id | value | formula | sources |"
        ) == 2
        assert "Input Assumptions" in draft.splitlines()
        assert "COSTS DURING CONSTRUCTION / CAPEX (including SPV costs)" in draft.splitlines()
        assert "Ratios" in draft.splitlines()
        assert "Project IRR / CAPEX (incl. SPV costs)" in draft.splitlines()
        assert "Input Assumptions" in draft
        assert "COSTS DURING CONSTRUCTION" in draft
        assert "CAPEX (including SPV costs)" in draft
        assert "base-case" in draft
        assert "scenario-2" in draft
        assert "gearing" in draft
        assert "scenario-4" in draft
        assert "| value | 300000000 |" in draft
        assert "| 11 |" in draft
        assert "| 22 |" in draft
        assert "| 44 |" in draft
        assert "Ratios" in draft
        assert "Project IRR" in draft
        assert "CAPEX (incl. SPV costs)" in draft
        assert "-75000" in draft
        assert "| Y3 | 0 |" in draft
        assert "-75000000" not in draft
        assert "cached" not in draft
        assert "zero_explicit" not in draft
        assert "Подтверждённого числа" not in draft
    keys = {call["row_key"] for call in parser.observation_calls}
    assert keys == {"build", "irr"}
    native = [call for call in parser.observation_calls if call["row_key"] == "build"]
    yearly = [call for call in parser.observation_calls if call["row_key"] == "irr"]
    assert all(call["period_ids"] == [] for call in native)
    assert all(call["limit"] == 48 for call in native)
    assert all(len(call["period_ids"]) == 40 for call in yearly)
    assert all(call["limit"] == 48 for call in yearly)
    assert all("Y25" in call["period_ids"] and "Y40" in call["period_ids"] for call in yearly)


def _ranker(*choices: tuple[str, dict[str, float]]) -> FakeRanker:
    ranker = FakeRanker().push("books", {"books": 0.9, "other": 0.05})
    for key, scores in choices:
        ranker.push(key, scores)
    return ranker


def _investment_parser() -> FakeParser:
    parser = FakeParser()
    parser.rows["job-1"] = [
        catalog_row(
            "invest",
            "Total Investment",
            sheet="Ratios",
            label_path=["Project IRR"],
            axis=["Ratios!r3"],
        ),
        _heading("irr-h", "Project IRR"),
    ]
    parser.axes = [
        {
            "id": "Ratios!r3",
            "periods": [{"period_key": "Y1"}, {"period_key": "Y5"}, {"period_key": "Y6"}],
        }
    ]
    inputs = [
        {"cell": "F12", "label": "Revenue", "value": "15", "period_id": "Y1", "depth": 1},
        {"cell": "F13", "label": "CAPEX", "value": "20", "period_id": "Y1", "depth": 1},
    ]
    first = observation("invest", "Y1", "-82610", "C1", label="Total Investment")
    first["formula"] = {"text": "=F12+F13", "precedents": inputs}
    fifth = observation(
        "invest", "Y5", "0", "C5", status="zero_explicit", label="Total Investment"
    )
    fifth["formula"] = {"text": "", "precedents": []}
    sixth = observation("invest", "Y6", "1", "C6", label="Total Investment")
    sixth["formula"] = {"text": "=F12+F13+1", "precedents": inputs}
    parser.observations[("job-1", "invest")] = [first, fifth, sixth]
    return parser


@pytest.mark.asyncio
async def test_a_formula_question_does_not_print_the_series() -> None:
    ranker = _ranker(
        ("values", {"values": 0.40, "structure": 0.35, "reading": 0.05}),
        ("structure", {"structure": 0.80, "values": 0.10}),
        ("formula", {"formula": 0.90, "inputs": 0.05, "adjustments": 0.02}),
    )
    snap = await _turn(
        _graph(_investment_parser(), ScriptedModel(), ranker),
        "Какая формула расчета Total Investment?",
        thread="formula",
    )
    draft = snap.values["draft"]
    assert "=F12+F13" in draft
    assert "Ratios" in draft
    assert "Project IRR" in draft
    assert "-82610" not in draft


@pytest.mark.asyncio
async def test_adjustments_are_the_broken_periods_only() -> None:
    ranker = _ranker(
        ("structure", {"structure": 0.90, "values": 0.05, "reading": 0.02}),
        ("adjustments", {"adjustments": 0.90, "formula": 0.05, "inputs": 0.02}),
    )
    snap = await _turn(
        _graph(_investment_parser(), ScriptedModel(), ranker),
        "Где ручная правка Total Investment?",
        thread="adjust",
    )
    draft = snap.values["draft"]
    assert "Y5" in draft
    assert "Y6" in draft
    assert "=F12+F13+1" in draft
    assert "-82610" not in draft
    assert "| Y1 |" not in draft


@pytest.mark.asyncio
async def test_values_keep_the_series_and_add_formula_and_inputs() -> None:
    snap = await _turn(
        _graph(_investment_parser(), ScriptedModel(), FakeRanker()),
        "Выведи мне Total Investment",
        thread="values",
    )
    draft = snap.values["draft"]
    assert "-82610" in draft
    assert "=F12+F13" in draft
    assert "Revenue F12 = 15" in draft
    assert "CAPEX F13 = 20" in draft
    assert "value_status" not in draft
    assert "normalized_value" not in draft


@pytest.mark.asyncio
async def test_a_reading_adds_no_new_number() -> None:
    question = "Проведи финансовый анализ Total Investment относительно финансовой отчетности"
    ranker = _ranker(("reading", {"reading": 0.90, "values": 0.05, "structure": 0.02}))
    model = ScriptedModel()
    snap = await _turn(
        _graph(_investment_parser(), model, ranker),
        question,
        thread="reading",
    )
    draft = snap.values["draft"]
    header = "| sheet | section | label | period_id | value | formula | sources |"
    assert "-82610" in draft
    assert draft.splitlines().count(header) == 1
    assert "отрицательная" not in draft
    assert "готовыми книгами" not in draft
    assert "Подтверждённого числа" not in draft
    assert model.seen == []
    asked = next(call for call in ranker.calls if "reading" in call["criteria"])
    assert "отчётност" not in asked["criteria"]["reading"]
    assert "таблиц" not in asked["criteria"]["reading"]
    assert "уже показан" not in asked["criteria"]["reading"]
    missed_model = ScriptedModel()
    missed = await _turn(
        _graph(_investment_parser(), missed_model, _ranker()),
        "выведи мне Total Investment",
        thread="reading-miss",
    )
    assert "-82610" in missed.values["draft"]
    assert missed.values["draft"].splitlines().count(header) == 1
    assert "Заключение по суммам" not in missed.values["draft"]
    assert missed_model.seen == []


@pytest.mark.asyncio
async def test_an_index_formula_does_not_become_columns() -> None:
    parser = FakeParser()
    row = catalog_row(
        "build",
        "CAPEX (including SPV costs)",
        sheet="Input Assumptions",
        label_path=["COSTS DURING CONSTRUCTION"],
    )
    row["axis_ids"] = []
    parser.rows["job-1"] = [row]
    precedents = [
        {"cell": "F25", "label": "CAPEX (including SPV costs)", "value": "1", "depth": 1},
        {"cell": "G25", "label": "CAPEX (including SPV costs)", "value": "1", "depth": 1},
        {"cell": "E12", "label": "Construction Cost (k£)", "value": "2", "depth": 1},
        {"cell": "F12", "label": "Construction Cost (k£)", "value": "3", "depth": 1},
        {"cell": "G12", "label": "Construction Cost (k£)", "value": "4", "depth": 1},
        {"cell": "D3", "label": "Scenario Chosen", "value": "1", "depth": 1},
    ]
    item = observation("build", "value", "300000000", "A1")
    item["formula"] = {"text": "INDEX(F25:O25,$D$3)", "precedents": precedents}
    parser.observations[("job-1", "build")] = [item]
    snap = await _turn(
        _graph(parser, ScriptedModel(), FakeRanker()),
        "выведи мне capex",
        thread="index",
    )
    draft = snap.values["draft"]
    assert "| sheet | section | label | period_id | value | formula | sources |" in (
        draft.splitlines()
    )
    assert "INDEX(F25:O25,$D$3)" in draft
    assert "300000000" in draft
    assert "Construction Cost (k£) E12:G12" in draft
    assert "Scenario Chosen D3 = 1" in draft
    header = next(line for line in draft.splitlines() if line.startswith("| sheet"))
    assert "F25" not in header
    assert "Construction Cost" not in header
    assert "Scenario Chosen" not in header


@pytest.mark.asyncio
async def test_a_follow_up_without_a_label_rereads_the_previous_row() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        catalog_row(
            "capex",
            "CAPEX (incl. SPV costs)",
            sheet="Ratios",
            label_path=["Project IRR"],
        )
    ]
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "Y1"}]}]
    item = observation("capex", "Y1", "-75000", "C1", label="CAPEX (incl. SPV costs)")
    item["formula"] = {
        "text": "-Construction!E12",
        "precedents": [
            {
                "cell": "E12",
                "label": "Construction Cost (k£)",
                "value": "-75000",
                "depth": 1,
            }
        ],
    }
    parser.observations[("job-1", "capex")] = [item]
    model = ScriptedModel().push_text("Show formula values")
    graph = _graph(parser, model, FakeRanker())
    await _turn(graph, "выведи мне capex", thread="follow-formula")
    snap = await _turn(graph, "выведи значений формул", thread="follow-formula")
    draft = snap.values["draft"]
    assert draft == _UNCLEAR
    assert "Construction Cost" not in draft


@pytest.mark.asyncio
async def test_a_row_fingerprint_is_not_the_cell_formula() -> None:
    parser = FakeParser()
    row = catalog_row(
        "build",
        "CAPEX (including SPV costs)",
        sheet="Input Assumptions",
        label_path=["COSTS DURING CONSTRUCTION"],
    )
    row["axis_ids"] = []
    parser.rows["job-1"] = [row]
    chosen = observation("build", "value", "300000000", "D25")
    chosen["formula"] = {
        "text": "INDEX(F25:O25,$D$3)",
        "class": "cross_period",
        "precedents": [
            {
                "cell": "F25",
                "label": "CAPEX (including SPV costs)",
                "value": "300000000",
                "depth": 1,
            },
            {
                "cell": "G25",
                "label": "CAPEX (including SPV costs)",
                "value": "300000000",
                "depth": 1,
            },
            {
                "cell": "H25",
                "label": "CAPEX (including SPV costs)",
                "value": "300000000",
                "depth": 1,
            },
            {
                "cell": "I25",
                "label": "CAPEX (including SPV costs)",
                "value": "300000000",
                "depth": 1,
            },
            {"cell": "D3", "label": "Scenario Chosen", "value": "1", "depth": 1},
        ],
    }
    fingerprint = "=INDEX(R[0]C[2]:R[0]C[11],R3C4)"
    periods = [
        chosen,
        *[
            _input_period("build", period, fingerprint)
            for period in ("base-case", "scenario-2", "gearing", "scenario-4")
        ],
    ]
    parser.observations[("job-1", "build")] = periods
    snap = await _turn(
        _graph(parser, ScriptedModel(), FakeRanker()),
        "выведи мне capex",
        thread="fingerprint",
    )
    draft = snap.values["draft"]
    assert "300000000" in draft
    assert "INDEX(F25:O25,$D$3)" in draft
    assert fingerprint not in draft
    assert "F25:O25" not in draft.replace("INDEX(F25:O25,$D$3)", "")
    assert "CAPEX (including SPV costs) F25:I25" in draft
    assert "Scenario Chosen D3 = 1" in draft
    assert "base-case" in draft
    assert "scenario-4" in draft


def _input_period(row_key: str, period: str, fingerprint: str) -> dict:
    item = observation(row_key, period, "300000000", "F25")
    item["formula"] = {"text": fingerprint, "class": None, "precedents": []}
    return item


@pytest.mark.asyncio
async def test_a_minus_stays_on_the_formula_not_the_source() -> None:
    parser = FakeParser()
    row = catalog_row(
        "capex",
        "CAPEX (incl. SPV costs)",
        sheet="Ratios",
        label_path=["Project IRR"],
    )
    row["axis_ids"] = []
    parser.rows["job-1"] = [row]
    item = observation("capex", "Y1", "-75000", "F8", label="CAPEX (incl. SPV costs)")
    item["formula"] = {
        "text": "-Construction!E12",
        "class": "same_period",
        "precedents": [
            {
                "cell": "E12",
                "label": "Construction Cost (k£)",
                "value": "75000",
                "depth": 1,
            }
        ],
    }
    parser.observations[("job-1", "capex")] = [item]
    snap = await _turn(
        _graph(parser, ScriptedModel(), FakeRanker()),
        "выведи мне capex",
        thread="signed-source",
    )
    draft = snap.values["draft"]
    assert "-75000" in draft
    assert "-Construction!E12" in draft
    assert "Construction Cost (k£) E12 = 75000" in draft
    assert "E12 = -75000" not in draft


def _alias_parser() -> FakeParser:
    parser = FakeParser()
    parser.rows["job-1"] = [
        catalog_row("ebitda-pl", "EBITDA", sheet="P&L"),
        catalog_row("ebitda-build", "EBITDA", sheet="Construction"),
        catalog_row("capex-build", "CAPEX", sheet="Construction"),
        _heading("irr-h", "Project IRR"),
        catalog_row(
            "irr",
            "CAPEX (incl. SPV costs)",
            sheet="Ratios",
            label_path=["Project IRR"],
        ),
        catalog_row("revenue", "Gross revenues", sheet="P&L"),
        catalog_row("opex", "OPEX", sheet="P&L"),
        catalog_row("asset", "Asset Value opening (k£)", sheet="Amortization"),
    ]
    parser.axes = _forecast("Y1")
    for key, label in (
        ("ebitda-pl", "EBITDA"),
        ("ebitda-build", "EBITDA"),
        ("capex-build", "CAPEX"),
        ("irr", "CAPEX (incl. SPV costs)"),
    ):
        parser.observations[("job-1", key)] = [observation(key, "Y1", "1", "C1", label=label)]
    return parser


async def _translated(parser: FakeParser, english: str, question: str, thread: str):
    model = ScriptedModel().push_text(english)
    ranker = FakeRanker().push("books", {"books": 0.9, "other": 0.05})
    snap = await _turn(
        _graph(parser, model, ranker),
        question,
        thread=thread,
    )
    return model, snap


@pytest.mark.asyncio
async def test_a_russian_name_is_translated_before_the_same_selector() -> None:
    parser = _alias_parser()
    model, snap = await _translated(
        parser,
        "Show EBITDA for all intervals",
        "Выведи мне ЕБИДА за все интервалы",
        "ru-ebitda",
    )
    draft = snap.values["draft"]
    assert [call["row_key"] for call in parser.observation_calls] == [
        "ebitda-pl",
        "ebitda-build",
    ]
    assert "EBITDA" in draft
    assert "CAPEX" not in draft
    assert "Gross revenues" not in draft
    assert "OPEX" not in draft
    assert "Asset Value" not in draft
    assert model.seen[-1]["tools"] == []
    assert "Переведи реплику" in model.seen[-1]["messages"][0]["content"]
    assert "На приветствие" not in model.seen[-1]["messages"][0]["content"]
    assert "Show EBITDA" not in draft
    header = "| sheet | section | label | period_id | value | formula | sources |"
    assert draft.splitlines().count(header) == 2

    parser = _alias_parser()
    _model, snap = await _translated(
        parser,
        "Show EBITDA and CAPEX",
        "Выведи ЕБИДА и КАПЕКС",
        "ru-pair",
    )
    assert [call["row_key"] for call in parser.observation_calls] == [
        "ebitda-pl",
        "ebitda-build",
        "capex-build",
        "irr",
    ]
    assert "Gross revenues" not in snap.values["draft"]
    assert "OPEX" not in snap.values["draft"]
    assert "Asset Value" not in snap.values["draft"]

    parser = _alias_parser()
    _model, snap = await _translated(
        parser,
        "EBITDA on the P&L sheet",
        "ЕБИДА на листе ПиЭль",
        "ru-sheet",
    )
    assert [call["row_key"] for call in parser.observation_calls] == ["ebitda-pl"]
    assert "Construction" not in snap.values["draft"]

    parser = _alias_parser()
    _model, snap = await _translated(
        parser,
        "Project IRR CAPEX (incl. SPV costs)",
        "Выведи проект ирр капекс",
        "ru-header",
    )
    assert [call["row_key"] for call in parser.observation_calls] == ["irr"]
    assert "CAPEX (including SPV costs)" not in snap.values["draft"]

    parser = _alias_parser()
    model, snap = await _translated(
        parser,
        "Show the book",
        "Выведи мне ЕБИДА за все интервалы",
        "ru-miss",
    )
    assert parser.observation_calls == []
    assert snap.values["draft"] == _UNCLEAR
    assert "Gross revenues" not in snap.values["draft"]
    assert model.seen[-1]["tools"] == []


@pytest.mark.asyncio
async def test_a_model_failure_during_translation_is_not_hidden_as_unclear() -> None:
    # Сбой модели при переводе — это недоступность, а не «нет перевода»:
    # ошибка идёт наверх (API отдаёт 503), а не прячется за «Не понял…».
    parser = _alias_parser()
    model = ScriptedModel().fail()
    ranker = FakeRanker().push("books", {"books": 0.9, "other": 0.05})
    with pytest.raises(ModelError):
        await _turn(
            _graph(parser, model, ranker),
            "Выведи мне ЕБИДА за все интервалы",
            thread="ru-model-down",
        )
    assert model.queue == []


def _value_row(key: str, label: str, **extra: object) -> dict:
    row = {
        "row_key": key,
        "label": label,
        "sheet": "Model",
        "label_path": [],
        "disposition": "mapped",
        "axis_ids": [],
    }
    row.update(extra)
    return row


def _live_fact(key: str, label: str, **extra: object) -> dict:
    row = {
        "row_key": key,
        "label": label,
        "sheet": "Model",
        "label_path": [],
        "disposition": None,
        "kind": "fact",
        "axis_ids": [],
    }
    row.update(extra)
    return row


def _heading(key: str, label: str, **extra: object) -> dict:
    row = {
        "row_key": key,
        "label": label,
        "sheet": "Model",
        "label_path": [],
        "disposition": None,
        "kind": "abstract",
        "axis_ids": [],
    }
    row.update(extra)
    return row


def _trace_node(node_id: str, row_key: str | None = None, depth: int = 0, **extra: object) -> dict:
    node: dict = {"node_id": node_id, "depth": depth}
    if row_key is not None:
        node["row_key"] = row_key
    node.update(extra)
    return node


def _trace_edge(source: str, target: str, kind: str | None = "ref") -> dict:
    edge: dict = {"source": source, "target": target}
    if kind is not None:
        edge["kind"] = kind
    return edge


def _trace(
    nodes: list[dict],
    edges: list[dict],
    *,
    origin: str = "ebitda",
    depth: int = 2,
    stopped: str | None = "complete",
) -> dict:
    document: dict = {
        "origin": origin,
        "direction": "dependents",
        "depth": depth,
        "nodes": nodes,
        "edges": edges,
    }
    if stopped is not None:
        document["stopped"] = stopped
    return document


def _influence_parser(catalog: list[dict], document: dict, *, origin: str = "ebitda") -> FakeParser:
    parser = FakeParser()
    parser.rows["job-1"] = catalog
    parser.traces[("job-1", origin)] = document
    return parser


def _tool_step(snap: object) -> dict:
    steps = [step for step in snap.values["steps"] if step.get("kind") == "tool"]
    assert len(steps) == 1
    return steps[0]


_PREFACE = (
    "Ниже перечислены подтверждённые зависимости в доступном графе. "
    "Полнота этого списка контрактом парсера не гарантируется."
)
_EMPTY_LINKS = "В доступном графе не найдено подтверждённых зависимостей."


@pytest.mark.asyncio
async def test_influence_lists_a_direct_row_before_an_indirect_one() -> None:
    document = _trace(
        [
            _trace_node("EBITDA!C10", "ebitda", cached_value="999999"),
            _trace_node("OCF!D20", "ocf", 1, cached_value="888888"),
            _trace_node("DSCR!E30", "dscr", 2, cached_value="777777"),
        ],
        [
            _trace_edge("OCF!D20", "EBITDA!C10"),
            _trace_edge("DSCR!E30", "OCF!D20"),
        ],
    )
    parser = _influence_parser(
        [_value_row("ebitda", "EBITDA"), _value_row("ocf", "OCF"), _value_row("dscr", "DSCR")],
        document,
    )
    parser.observations[("job-1", "ocf")] = [observation("ocf", "Y1", "11", "D20", label="OCF")]
    parser.observations[("job-1", "dscr")] = [observation("dscr", "Y1", "22", "E30", label="DSCR")]
    model = ScriptedModel()
    ranker = FakeRanker()
    snap = await _turn(_graph(parser, model, ranker), "На что влияет EBITDA?")
    text = snap.values["draft"]
    assert text.startswith("На что влияет строка «") and _PREFACE in text.splitlines()[0]
    assert "все зависимые" not in text
    direct, indirect = text.split("Косвенные зависимости", maxsplit=1)
    assert "Прямые зависимости" in direct
    assert "через" not in direct
    assert "через OCF" in indirect
    assert "999999" not in text
    assert "888888" not in text
    assert "777777" not in text
    step = _tool_step(snap)
    assert step["name"] == "trace_dependents"
    assert "precedent_depth" not in step
    dscr = next(row for row in step["rows"] if row["row_key"] == "dscr")
    assert dscr["chain"] == ["ebitda", "ocf", "dscr"]
    assert dscr["depth"] == 2
    assert model.seen == []
    assert ranker.calls == []
    assert snap.values["draft"] != SCOPE_REPLY
    assert snap.values["satisfactory"] is True
    assert parser.trace_calls == [
        {"job_id": "job-1", "origin": "ebitda", "direction": "dependents", "depth": 2}
    ]
    assert parser.list_row_calls == ["job-1"]


@pytest.mark.asyncio
async def test_a_revenue_bridge_keeps_three_edges_in_the_step() -> None:
    document = _trace(
        [
            _trace_node("EBITDA!C10", "ebitda"),
            _trace_node("Revenue!B2", "revenue", 1),
            _trace_node("Revenue!C2", "revenue", 2),
            _trace_node("OCF!D20", "ocf", 3),
        ],
        [
            _trace_edge("Revenue!B2", "EBITDA!C10"),
            _trace_edge("Revenue!C2", "Revenue!B2"),
            _trace_edge("OCF!D20", "Revenue!C2"),
        ],
        depth=3,
    )
    parser = _influence_parser(
        [
            _value_row("ebitda", "EBITDA"),
            _value_row("revenue", "Revenue"),
            _value_row("ocf", "OCF"),
        ],
        document,
    )
    model = ScriptedModel()
    settings = Settings(_env_file=None, dependent_depth=3)
    snap = await _turn(
        _graph(parser, model, settings=settings),
        "На что влияет EBITDA?",
    )
    step = _tool_step(snap)
    ocf = next(row for row in step["rows"] if row["row_key"] == "ocf")
    assert ocf["chain"] == ["ebitda", "revenue", "ocf"]
    assert ocf["depth"] == 3
    assert "через Revenue" in snap.values["draft"]
    assert parser.trace_calls[0]["depth"] == 3
    assert model.seen == []


@pytest.mark.asyncio
async def test_direct_rows_follow_the_node_list() -> None:
    document = _trace(
        [
            _trace_node("Model!C10", "ebitda"),
            _trace_node("Revenue!D20", "revenue", 1),
            _trace_node("OCF!E30", "ocf", 1),
        ],
        [
            _trace_edge("OCF!E30", "Model!C10"),
            _trace_edge("Revenue!D20", "Model!C10"),
        ],
    )
    parser = _influence_parser(
        [
            _value_row("ebitda", "EBITDA"),
            _value_row("revenue", "Revenue"),
            _value_row("ocf", "OCF"),
        ],
        document,
    )
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    text = snap.values["draft"]
    assert text.index("Revenue") < text.index("OCF")


@pytest.mark.asyncio
async def test_a_catalog_label_wins_over_the_observation_and_the_node() -> None:
    document = _trace(
        [
            _trace_node("Model!C10", "ebitda"),
            _trace_node("OCF!D20", "ocf", 1, label="Из узла"),
        ],
        [_trace_edge("OCF!D20", "Model!C10")],
    )
    parser = _influence_parser(
        [_value_row("ebitda", "EBITDA"), _value_row("ocf", "Из каталога")],
        document,
    )
    parser.observations[("job-1", "ocf")] = [
        observation("ocf", "Y1", "11", "D20", label="Из наблюдения")
    ]
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    text = snap.values["draft"]
    assert "Из каталога" in text
    assert "Из наблюдения" not in text
    assert "Из узла" not in text


@pytest.mark.asyncio
async def test_an_observation_label_is_used_when_the_catalog_label_is_blank() -> None:
    document = _trace(
        [_trace_node("Model!C10", "ebitda"), _trace_node("OCF!D20", "ocf", 1)],
        [_trace_edge("OCF!D20", "Model!C10")],
    )
    parser = _influence_parser(
        [_value_row("ebitda", "EBITDA"), _value_row("ocf", "   ")],
        document,
    )
    parser.observations[("job-1", "ocf")] = [
        observation("ocf", "Y1", "11", "D20", label="Из наблюдения")
    ]
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    assert "Из наблюдения" in snap.values["draft"]


@pytest.mark.asyncio
async def test_a_blank_label_falls_back_to_the_row_key() -> None:
    document = _trace(
        [
            _trace_node("Model!C10", "ebitda"),
            _trace_node("OCF!D20", "ocf-row", 1, label="Из узла"),
        ],
        [_trace_edge("OCF!D20", "Model!C10")],
    )
    parser = _influence_parser(
        [_value_row("ebitda", "EBITDA"), _value_row("ocf-row", " ")],
        document,
        origin="ebitda",
    )
    parser.traces[("job-1", "ebitda")] = document
    parser.observations[("job-1", "ocf-row")] = [
        observation("ocf-row", "Y1", "11", "D20", label=" ")
    ]
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    text = snap.values["draft"]
    assert "ocf-row" in text
    assert "Из узла" not in text


@pytest.mark.asyncio
async def test_a_bad_trace_is_schema_and_not_an_empty_walk() -> None:
    nodes = [_trace_node("Model!C10", "ebitda"), _trace_node("OCF!D20", "ocf", 1)]
    edges = [_trace_edge("OCF!D20", "Model!C10")]
    precedents = _trace(nodes, edges)
    precedents["direction"] = "precedents"
    foreign = _trace(nodes, edges, origin="other")
    missing = _trace([{"node_id": "Model!C10", "row_key": "ebitda"}], [])
    for document in (precedents, foreign, missing):
        parser = _influence_parser([_value_row("ebitda", "EBITDA")], document)
        snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
        assert snap.values["gaps"] == ["schema"]
        assert "Прямые зависимости" not in snap.values["draft"]
        assert "не найдено" not in snap.values["draft"]
        assert snap.values["steps"][0]["kind"] == "verdict"


@pytest.mark.asyncio
async def test_two_cells_of_one_row_request_observations_once() -> None:
    document = _trace(
        [
            _trace_node("Model!C10", "ebitda"),
            _trace_node("OCF!D20", "ocf", 1),
            _trace_node("OCF!E20", "ocf", 1),
        ],
        [
            _trace_edge("OCF!D20", "Model!C10"),
            _trace_edge("OCF!E20", "Model!C10"),
        ],
    )
    parser = _influence_parser(
        [_value_row("ebitda", "EBITDA"), _value_row("ocf", "OCF")],
        document,
    )
    parser.observations[("job-1", "ocf")] = [
        observation("ocf", "Y2", "11", "D20", label="OCF", scale="k", scale_factor=1000),
        observation("ocf", "Y1", "12", "E20", label="OCF", scale="k", scale_factor=1000),
    ]
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    assert [call["row_key"] for call in parser.observation_calls] == ["ocf"]
    call = parser.observation_calls[0]
    assert call["precedent_depth"] == 1
    assert call["period_ids"] == []
    assert call["limit"] == 24
    text = snap.values["draft"]
    assert text.index("Y2") < text.index("Y1")
    assert "тыс." in text


@pytest.mark.asyncio
async def test_observation_truncation_follows_the_flag() -> None:
    document = _trace(
        [_trace_node("Model!C10", "ebitda"), _trace_node("OCF!D20", "ocf", 1)],
        [_trace_edge("OCF!D20", "Model!C10")],
    )
    settings = Settings(_env_file=None, dependent_observation_limit=2)
    parser = _influence_parser(
        [_value_row("ebitda", "EBITDA"), _value_row("ocf", "OCF")],
        document,
    )
    parser.observations[("job-1", "ocf")] = [
        observation("ocf", "Y1", "11", "D20", label="OCF"),
        observation("ocf", "Y2", "12", "E20", label="OCF"),
    ]
    snap = await _turn(
        _graph(parser, ScriptedModel(), settings=settings),
        "На что влияет EBITDA?",
    )
    assert "Показана только часть интервала." not in snap.values["draft"]
    parser.observations[("job-1", "ocf")].append(
        observation("ocf", "Y3", "13", "F20", label="OCF")
    )
    snap = await _turn(
        _graph(parser, ScriptedModel(), settings=settings),
        "На что влияет EBITDA?",
        thread="thread-trunc",
    )
    assert "Показана только часть интервала." in snap.values["draft"]
    assert "trace:truncated:ocf" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


@pytest.mark.asyncio
async def test_the_row_cap_does_not_claim_the_whole_book() -> None:
    nodes = [_trace_node("Model!C10", "ebitda")]
    edges = []
    catalog = [_value_row("ebitda", "EBITDA")]
    for index in range(6):
        key = f"row-{index}"
        nodes.append(_trace_node(f"Dep!A{index + 1}", key, 1))
        edges.append(_trace_edge(f"Dep!A{index + 1}", "Model!C10"))
        catalog.append(_value_row(key, f"Row {index}"))
    document = _trace(nodes, edges, stopped="complete")
    parser = _influence_parser(catalog, document)
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    text = snap.values["draft"]
    assert "Показаны 4 из 6 найденных в пределах выполненного обхода." in text
    assert "интервала" not in text
    assert "trace:rows" in snap.values["gaps"]
    assert "всего" not in text
    document["stopped"] = "depth"
    parser = _influence_parser(catalog, document)
    snap = await _turn(
        _graph(parser, ScriptedModel()),
        "На что влияет EBITDA?",
        thread="thread-depth-cap",
    )
    text = snap.values["draft"]
    assert "Показаны 4 из 6 найденных в пределах выполненного обхода." in text
    assert "Обход зависимостей остановлен на глубине." in text
    assert "trace:depth" in snap.values["gaps"]
    assert "trace:rows" in snap.values["gaps"]
    assert "всего" not in text
    assert "интервала" not in text


@pytest.mark.asyncio
async def test_a_depth_stop_with_only_the_origin_has_no_empty_phrase() -> None:
    document = _trace([_trace_node("Model!C10", "ebitda")], [], stopped="depth")
    parser = _influence_parser([_value_row("ebitda", "EBITDA")], document)
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    text = snap.values["draft"]
    assert "Обход зависимостей остановлен на глубине." in text
    assert _EMPTY_LINKS not in text
    assert _PREFACE not in text


@pytest.mark.asyncio
async def test_a_leaf_without_edges_states_the_available_graph() -> None:
    for stopped in ("leaf", "complete"):
        document = _trace([_trace_node("Model!C10", "ebitda")], [], stopped=stopped)
        parser = _influence_parser([_value_row("ebitda", "EBITDA")], document)
        snap = await _turn(
            _graph(parser, ScriptedModel()),
            "На что влияет EBITDA?",
            thread=f"thread-{stopped}",
        )
        text = snap.values["draft"]
        assert text.startswith("На что влияет строка «") and _PREFACE in text.splitlines()[0]
        assert _EMPTY_LINKS in text
        assert "не нашёл" not in text
        assert "граф полон" not in text
        assert "trace:depth" not in snap.values["gaps"]
        assert snap.values["satisfactory"] is True


@pytest.mark.asyncio
async def test_a_repeated_visit_is_not_called_a_cycle() -> None:
    document = _trace(
        [
            _trace_node("Model!C10", "ebitda"),
            _trace_node("Model!A1", "left", 1),
            _trace_node("Model!B1", "right", 1),
            _trace_node("OCF!D20", "ocf", 2),
        ],
        [
            _trace_edge("Model!A1", "Model!C10"),
            _trace_edge("Model!B1", "Model!C10"),
            _trace_edge("OCF!D20", "Model!A1"),
            _trace_edge("OCF!D20", "Model!B1"),
        ],
        stopped="cycle",
    )
    parser = _influence_parser(
        [
            _value_row("ebitda", "EBITDA"),
            _value_row("left", "Left"),
            _value_row("right", "Right"),
            _value_row("ocf", "OCF"),
        ],
        document,
    )
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    text = snap.values["draft"]
    assert "повторное достижение" in text
    assert "цикл" not in text.casefold()
    assert "trace:cycle" in snap.values["gaps"]


@pytest.mark.asyncio
async def test_an_unreached_row_is_not_printed_as_a_value() -> None:
    document = _trace(
        [
            _trace_node("Model!C10", "ebitda"),
            _trace_node("Spare!A1", "spare", 1),
        ],
        [],
    )
    parser = _influence_parser(
        [_value_row("ebitda", "EBITDA"), _value_row("spare", "Spare")],
        document,
    )
    parser.observations[("job-1", "spare")] = [
        observation("spare", "Y1", "777", "A1", label="Spare")
    ]
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    text = snap.values["draft"]
    assert "777" not in text
    assert "Связь со строкой Spare в рёбрах графа не подтверждена." in text
    assert "trace:edge" in snap.values["gaps"]
    assert _EMPTY_LINKS not in text


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [httpx.ReadTimeout("timeout"), ValueError("bad json"), None])
async def test_missing_second_dependent_keeps_the_first_value(error, caplog) -> None:
    document = _trace(
        [_trace_node("Model!C10", "ebitda"), _trace_node("OCF!D20", "ocf", 1),
         _trace_node("DSCR!E30", "dscr", 2)],
        [_trace_edge("OCF!D20", "Model!C10"), _trace_edge("DSCR!E30", "OCF!D20")],
    )
    parser = _influence_parser(
        [_value_row("ebitda", "EBITDA"), _value_row("ocf", "OCF"), _value_row("dscr", "DSCR")],
        document,
    )
    parser.observations["job-1", "ocf"] = [observation("ocf", "Y1", "913", "D20")]
    if error is not None:
        parser.observation_errors["job-1", "dscr"] = error
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    assert [call["row_key"] for call in parser.observation_calls] == ["ocf", "dscr"]
    assert "913" in snap.values["draft"] and "DSCR" in snap.values["draft"]
    assert "observation:dscr" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert any(r.levelno == logging.WARNING and "dependent read" in r.message
               for r in caplog.records)


@pytest.mark.asyncio
async def test_a_depth_stop_keeps_an_observation_failure() -> None:
    document = _trace(
        [_trace_node("Model!C10", "ebitda"), _trace_node("OCF!D20", "ocf", 1)],
        [_trace_edge("OCF!D20", "Model!C10")],
        stopped="depth",
    )
    parser = _influence_parser(
        [_value_row("ebitda", "EBITDA"), _value_row("ocf", "OCF")],
        document,
    )
    parser.observation_errors[("job-1", "ocf")] = ParserError(500, "boom")
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    text = snap.values["draft"]
    assert "Обход зависимостей остановлен на глубине." in text
    assert "Строку OCF прочитать не удалось." in text
    assert _EMPTY_LINKS not in text
    assert "trace:depth" in snap.values["gaps"]
    assert "observation:ocf" in snap.values["gaps"]


@pytest.mark.asyncio
async def test_a_failed_dependent_read_is_logged_with_status_and_code(
    caplog: pytest.LogCaptureFixture,
) -> None:
    document = _trace(
        [_trace_node("Model!C10", "ebitda"), _trace_node("OCF!D20", "ocf", 1)],
        [_trace_edge("OCF!D20", "Model!C10")],
    )
    parser = _influence_parser(
        [_value_row("ebitda", "EBITDA"), _value_row("ocf", "OCF")],
        document,
    )
    parser.observation_errors[("job-1", "ocf")] = ParserError(500, "boom")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("status=500 code=boom" in line and "dependent read" in line for line in warnings)


@pytest.mark.asyncio
async def test_an_empty_model_answer_is_a_gap_and_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = ScriptedModel().push_text("").push_text("")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _turn(_graph(FakeParser(), model), "Что-нибудь")
    assert snap.values["draft"] == "Не удалось получить ответ."
    assert "empty_answer" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(line.startswith("model answer empty") for line in warnings)


@pytest.mark.asyncio
async def test_a_failed_read_is_not_replaced_with_an_empty_walk() -> None:
    document = _trace(
        [_trace_node("Model!C10", "ebitda"), _trace_node("OCF!D20", "ocf", 1)],
        [_trace_edge("OCF!D20", "Model!C10")],
    )
    parser = _influence_parser(
        [_value_row("ebitda", "EBITDA"), _value_row("ocf", "OCF")],
        document,
    )
    parser.observation_errors[("job-1", "ocf")] = ParserError(500, "boom")
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    text = snap.values["draft"]
    assert "Строку OCF прочитать не удалось." in text
    assert _EMPTY_LINKS not in text
    assert "| --- |" not in text


@pytest.mark.asyncio
async def test_range_links_and_caps_are_spoken() -> None:
    confirmed = _trace(
        [_trace_node("Model!C10", "ebitda"), _trace_node("OCF!D20", "ocf", 1)],
        [_trace_edge("OCF!D20", "Model!C10:C12", "range")],
    )
    parser = _influence_parser(
        [_value_row("ebitda", "EBITDA"), _value_row("ocf", "OCF")],
        confirmed,
    )
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    assert "OCF" in snap.values["draft"]
    assert "trace:cap" not in snap.values["gaps"]

    capped = _trace(
        [
            _trace_node("Model!C10", "ebitda"),
            _trace_node("Model!C5000", None),
            _trace_node("OCF!D20", "ocf", 1),
        ],
        [_trace_edge("OCF!D20", "Model!C:C", "range")],
    )
    parser = _influence_parser(
        [_value_row("ebitda", "EBITDA"), _value_row("ocf", "OCF")],
        capped,
    )
    snap = await _turn(
        _graph(parser, ScriptedModel()),
        "На что влияет EBITDA?",
        thread="thread-cap",
    )
    text = snap.values["draft"]
    assert "OCF" in text
    assert "Узлов этого ответа вне развёртки: 1" in text
    assert "trace:cap" in snap.values["gaps"]
    assert _EMPTY_LINKS not in text

    missing = _trace([_trace_node("Model!C10", "ebitda")], [])
    parser = _influence_parser([_value_row("ebitda", "EBITDA")], missing)
    snap = await _turn(
        _graph(parser, ScriptedModel()),
        "На что влияет EBITDA?",
        thread="thread-no-edge",
    )
    assert "trace:cap" not in snap.values["gaps"]


@pytest.mark.asyncio
async def test_kind_and_coordinates_are_spoken_without_a_false_hop() -> None:
    nodes = [
        _trace_node("Model!C10", "ebitda"),
        _trace_node("Model!C11", "ebitda"),
        _trace_node("Model!C12", "ebitda"),
        _trace_node("OCF!D20", "ocf", 1),
    ]
    document = _trace(nodes, [_trace_edge("OCF!D20", "Model!C10:C12", "ref")])
    parser = _influence_parser(
        [_value_row("ebitda", "EBITDA"), _value_row("ocf", "OCF")],
        document,
    )
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    assert "не является диапазоном" in snap.values["draft"]
    assert "trace:kind" in snap.values["gaps"]
    assert "Прямые зависимости" not in snap.values["draft"]

    unread = _trace(
        [
            _trace_node("n1", "ebitda", sheet="", addr=""),
            _trace_node("OCF!D20", "ocf", 1),
        ],
        [_trace_edge("OCF!D20", "Model!C10:C12", "range")],
    )
    parser = _influence_parser([_value_row("ebitda", "EBITDA")], unread)
    snap = await _turn(
        _graph(parser, ScriptedModel()),
        "На что влияет EBITDA?",
        thread="thread-addr",
    )
    assert "прочитать не удалось" in snap.values["draft"]
    assert "trace:addr" in snap.values["gaps"]
    assert "вне развёртки" not in snap.values["draft"]

    mismatch = _trace(
        [
            _trace_node("Model!C11", "ebitda", sheet="Model", addr="C10"),
            _trace_node("OCF!D20", "ocf", 1),
        ],
        [_trace_edge("OCF!D20", "Model!C10:C12", "range")],
    )
    parser = _influence_parser([_value_row("ebitda", "EBITDA")], mismatch)
    snap = await _turn(
        _graph(parser, ScriptedModel()),
        "На что влияет EBITDA?",
        thread="thread-mismatch",
    )
    assert "не сходятся" in snap.values["draft"]
    assert "Прямые зависимости" not in snap.values["draft"]


@pytest.mark.asyncio
async def test_cap_phrases_are_grouped() -> None:
    nodes = [_trace_node(f"Model!C{5000 + index}", None) for index in range(4)]
    nodes.append(_trace_node("OCF!D20", None, 1))
    document = _trace(nodes, [_trace_edge("OCF!D20", "Model!C:C", "range")])
    parser = _influence_parser([_value_row("ebitda", "EBITDA")], document)
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    text = snap.values["draft"]
    assert text.count("Узлов этого ответа вне развёртки: 4") == 1
    assert snap.values["gaps"].count("trace:cap") == 1
    assert "Model!C5003" not in text

    wide_nodes = []
    wide_edges = []
    for index, column in enumerate("ABCDEF"):
        wide_nodes.append(_trace_node(f"Formula!Z{index + 1}", None, 1))
        wide_nodes.append(_trace_node(f"Model!{column}5000", None))
        wide_edges.append(
            _trace_edge(f"Formula!Z{index + 1}", f"Model!{column}:{column}", "range")
        )
    parser = _influence_parser(
        [_value_row("ebitda", "EBITDA")],
        _trace(wide_nodes, wide_edges),
    )
    snap = await _turn(
        _graph(parser, ScriptedModel()),
        "На что влияет EBITDA?",
        thread="thread-wide",
    )
    text = snap.values["draft"]
    assert text.count("развёрнута не целиком") == 5
    assert "Ещё ссылок с неполной развёрткой: 1." in text
    assert snap.values["gaps"].count("trace:cap") == 1


@pytest.mark.asyncio
async def test_a_broken_trace_element_does_not_crash() -> None:
    document = _trace([None], [{}])  # type: ignore[list-item]
    parser = _influence_parser([_value_row("ebitda", "EBITDA")], document)
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    assert snap.values["gaps"] == ["schema"]
    assert "не найдено" not in snap.values["draft"]


@pytest.mark.asyncio
async def test_a_missing_stopped_field_hides_the_empty_phrase() -> None:
    document = _trace([_trace_node("Model!C10", "ebitda")], [], stopped=None)
    parser = _influence_parser([_value_row("ebitda", "EBITDA")], document)
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    text = snap.values["draft"]
    assert _EMPTY_LINKS not in text
    assert "Парсер не сообщил, чем закончился обход." in text
    assert "trace:stopped" in snap.values["gaps"]


@pytest.mark.asyncio
async def test_empty_and_input_stops_hide_dependency_blocks() -> None:
    empty = _trace([], [], stopped="empty")
    parser = _influence_parser([_value_row("ebitda", "EBITDA")], empty)
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    assert snap.values["draft"] == "Исходная строка в графе не найдена."
    assert snap.values["gaps"] == ["trace:empty"]
    assert _EMPTY_LINKS not in snap.values["draft"]

    entered = _trace(
        [_trace_node("Model!C10", "ebitda"), _trace_node("OCF!D20", "ocf", 1)],
        [_trace_edge("OCF!D20", "Model!C10")],
        stopped="input",
    )
    parser = _influence_parser(
        [_value_row("ebitda", "EBITDA"), _value_row("ocf", "OCF")],
        entered,
    )
    snap = await _turn(
        _graph(parser, ScriptedModel()),
        "На что влияет EBITDA?",
        thread="thread-input",
    )
    assert snap.values["draft"] == "Ответ обхода зависимостей помечен статусом обхода входов."
    assert "Прямые зависимости" not in snap.values["draft"]
    assert snap.values["gaps"] == ["trace:input"]


@pytest.mark.asyncio
async def test_a_trace_500_is_logged_without_a_step(caplog: pytest.LogCaptureFixture) -> None:
    parser = _influence_parser([_value_row("ebitda", "EBITDA")], _trace([], []))
    parser.trace_error = ParserError(500, "parser_boom")
    model = ScriptedModel()
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
        snap = await _turn(_graph(parser, model), "На что влияет EBITDA?")
    text = snap.values["draft"]
    assert text == "Не удалось прочитать граф зависимостей."
    assert "Книга не найдена." not in text
    assert "500" not in text
    assert "parser_boom" not in text
    assert snap.values["gaps"] == ["trace:error:parser_boom"]
    assert snap.values["satisfactory"] is False
    assert all(step.get("name") != "trace_dependents" for step in snap.values["steps"])
    assert all(step.get("kind") in {"tool", "verdict"} for step in snap.values["steps"])
    assert caplog.text.count("trace dependents failed") == 1
    assert (
        "trace dependents failed job_id=job-1 origin=ebitda depth=2 status=500 code=parser_boom"
        in caplog.text
    )
    assert model.seen == []


@pytest.mark.asyncio
async def test_a_building_book_is_not_logged_as_a_trace_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = _influence_parser([_value_row("ebitda", "EBITDA")], _trace([], []))
    parser.trace_error = ParserError(409, "report_not_ready")
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
        snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    assert snap.values["draft"] == "Книга ещё собирается."
    assert snap.values["gaps"] == ["trace:not_ready"]
    assert all(step.get("name") != "trace_dependents" for step in snap.values["steps"])
    assert "trace dependents failed" not in caplog.text


@pytest.mark.asyncio
async def test_one_observation_failure_leaves_the_other_row() -> None:
    document = _trace(
        [
            _trace_node("Model!C10", "ebitda"),
            _trace_node("OCF!D20", "ocf", 1),
            _trace_node("DSCR!E30", "dscr", 1),
        ],
        [
            _trace_edge("OCF!D20", "Model!C10"),
            _trace_edge("DSCR!E30", "Model!C10"),
        ],
    )
    parser = _influence_parser(
        [
            _value_row("ebitda", "EBITDA"),
            _value_row("ocf", "OCF"),
            _value_row("dscr", "DSCR"),
        ],
        document,
    )
    parser.observations[("job-1", "dscr")] = [observation("dscr", "Y1", "22", "E30", label="DSCR")]
    parser.observation_errors[("job-1", "ocf")] = ParserError(500, "boom")
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    text = snap.values["draft"]
    assert text.startswith("На что влияет строка «") and _PREFACE in text.splitlines()[0]
    assert "Строку OCF прочитать не удалось." in text
    assert "22" in text
    assert "observation:ocf" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


@pytest.mark.asyncio
async def test_a_bridge_without_a_row_key_is_indirect_and_has_no_via() -> None:
    document = _trace(
        [
            _trace_node("EBITDA!C10", "ebitda"),
            _trace_node("Model!Z1", None, 1),
            _trace_node("OCF!D20", "ocf", 2),
        ],
        [
            _trace_edge("Model!Z1", "EBITDA!C10"),
            _trace_edge("OCF!D20", "Model!Z1"),
        ],
    )
    parser = _influence_parser(
        [_value_row("ebitda", "EBITDA"), _value_row("ocf", "OCF")],
        document,
    )
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    text = snap.values["draft"]
    assert "Косвенные зависимости" in text
    assert "Прямые зависимости" not in text
    assert "через" not in text
    step = _tool_step(snap)
    assert step["rows"] == [
        {"row_key": "ocf", "label": "OCF", "depth": 2, "chain": ["ebitda", "ocf"]}
    ]


@pytest.mark.asyncio
async def test_influence_runs_before_the_ranker_for_one_value_label() -> None:
    document = _trace([_trace_node("Model!C10", "ebitda")], [], stopped="leaf")
    parser = _influence_parser([_value_row("ebitda", "EBITDA")], document)
    model = ScriptedModel()
    ranker = FakeRanker()
    snap = await _turn(_graph(parser, model, ranker), "На что влияет EBITDA?")
    assert ranker.calls == []
    assert model.seen == []
    assert snap.values["draft"] != SCOPE_REPLY
    assert parser.trace_calls[0]["origin"] == "ebitda"


@pytest.mark.asyncio
async def test_a_section_child_does_not_take_the_influence_fast_path() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        {
            "label": "EBITDA",
            "row_key": "ebitda-h",
            "disposition": "header",
            "kind": "abstract",
            "sheet": "Model",
            "axis_ids": [],
        },
        _value_row("margin", "Margin", label_path=["EBITDA"]),
    ]
    parser.traces[("job-1", "margin")] = _trace(
        [_trace_node("Model!C10", "margin")],
        [],
        origin="margin",
    )
    ranker = FakeRanker()
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker),
        "На что влияет EBITDA?",
    )
    assert all(call["origin"] != "margin" for call in parser.trace_calls)
    assert parser.trace_calls == []
    assert ranker.calls == []
    assert "заголовок раздела" in snap.values["user_question"]
    assert "1. Margin" in snap.values["user_question"]


@pytest.mark.asyncio
async def test_an_ambiguous_label_does_not_trace() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        _value_row("ebitda", "EBITDA"),
        {
            "label": "EBITDA",
            "row_key": "ebitda-h",
            "disposition": "header",
            "kind": "abstract",
            "sheet": "Model",
            "axis_ids": [],
        },
    ]
    parser.traces[("job-1", "ebitda")] = _trace([_trace_node("Model!C10", "ebitda")], [])
    model = ScriptedModel()
    snap = await _turn(_graph(parser, model), "На что влияет EBITDA?")
    assert parser.trace_calls == []
    assert model.seen == []
    assert "«EBITDA» - заголовок раздела" in snap.values["user_question"]
    assert [item["value"] for item in snap.values["ask"]["options"]] == ["ebitda"]


@pytest.mark.asyncio
async def test_two_influence_labels_do_not_pick_the_first_row() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        _value_row("ebitda", "EBITDA"),
        _value_row("revenue", "Revenue"),
    ]
    parser.traces[("job-1", "ebitda")] = _trace([_trace_node("Model!C10", "ebitda")], [])
    parser.traces[("job-1", "revenue")] = _trace(
        [_trace_node("Model!D10", "revenue")],
        [],
        origin="revenue",
    )
    model = ScriptedModel()
    snap = await _turn(_graph(parser, model), "На что влияет EBITDA и Revenue?")
    assert parser.trace_calls == []
    assert model.seen == []
    assert "1. EBITDA" in snap.values["user_question"]
    assert "2. Revenue" in snap.values["user_question"]
    assert "trace_dependents" not in {step.get("name") for step in snap.values["steps"]}


@pytest.mark.asyncio
async def test_a_plain_question_reads_a_live_fact_and_does_not_trace() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        {
            "label": "EBITDA",
            "row_key": "ebitda",
            "disposition": None,
            "kind": "fact",
            "sheet": "P&L",
            "axis_ids": [],
            "label_path": ["P&L"],
        }
    ]
    parser.observations[("job-1", "ebitda")] = [
        observation("ebitda", "Y1", "10", "C13", label="EBITDA")
    ]
    parser.traces[("job-1", "ebitda")] = _trace([_trace_node("P&L!C13", "ebitda")], [])
    snap = await _turn(_graph(parser, ScriptedModel()), "Какой EBITDA?")
    assert parser.trace_calls == []
    assert parser.observation_calls[-1]["row_key"] == "ebitda"
    assert "EBITDA" in snap.values["draft"]
    assert snap.values["draft"] != _UNCLEAR


@pytest.mark.asyncio
async def test_a_section_question_reads_live_children_and_does_not_trace() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        {
            "label": "CAPEX",
            "row_key": "capex-h",
            "disposition": None,
            "kind": "abstract",
            "sheet": "Construction",
            "axis_ids": [],
        },
        {
            "label": "Construction Cost (k£)",
            "row_key": "cost",
            "disposition": None,
            "kind": "fact",
            "sheet": "Construction",
            "axis_ids": [],
            "label_path": ["CAPEX"],
        },
        {
            "label": "Total Costs (k£)",
            "row_key": "total",
            "disposition": None,
            "kind": "fact",
            "sheet": "Construction",
            "axis_ids": [],
            "label_path": ["CAPEX"],
        },
    ]
    parser.observations[("job-1", "cost")] = [
        observation("cost", "Y1", "5", "C6", label="Construction Cost (k£)")
    ]
    parser.observations[("job-1", "total")] = [
        observation("total", "Y1", "9", "C8", label="Total Costs (k£)")
    ]
    snap = await _turn(_graph(parser, ScriptedModel()), "Что входит в CAPEX?")
    assert parser.trace_calls == []
    assert {call["row_key"] for call in parser.observation_calls} == {"cost", "total"}
    assert "Construction Cost" in snap.values["draft"]
    assert "Total Costs" in snap.values["draft"]


@pytest.mark.asyncio
async def test_two_sections_are_read_when_a_label_core_clears_the_selector() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        _heading("capex-h", "CAPEX", sheet="Construction"),
        _live_fact(
            "cost",
            "Construction Cost (k£)",
            sheet="Construction",
            label_path=["CAPEX"],
        ),
        _live_fact(
            "spv",
            "CAPEX (including SPV costs)",
            sheet="Input Assumptions",
            label_path=["COSTS DURING CONSTRUCTION"],
        ),
        _heading("uses-h", "Uses", sheet="Construction"),
        _live_fact(
            "fee",
            "Arrangement fee (k£)",
            sheet="Construction",
            label_path=["Uses"],
        ),
    ]
    parser.observations[("job-1", "cost")] = [
        observation("cost", "Y1", "5", "C6", label="Construction Cost (k£)")
    ]
    parser.observations[("job-1", "fee")] = [
        observation("fee", "Y1", "2", "C14", label="Arrangement fee (k£)")
    ]
    snap = await _turn(_graph(parser, ScriptedModel()), "Что в разделах CAPEX и Uses?")
    assert parser.trace_calls == []
    assert {call["row_key"] for call in parser.observation_calls} == {"cost", "fee"}
    assert "Construction Cost" in snap.values["draft"]
    assert "Arrangement fee" in snap.values["draft"]
    assert snap.values["draft"] != _UNCLEAR


@pytest.mark.asyncio
async def test_a_plain_ebitda_question_does_not_trace() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [_value_row("ebitda", "EBITDA")]
    parser.traces[("job-1", "ebitda")] = _trace([_trace_node("Model!C10", "ebitda")], [])
    snap = await _turn(_graph(parser, ScriptedModel()), "Какой EBITDA?")
    assert parser.trace_calls == []
    assert "trace_dependents" not in {step.get("name") for step in snap.values["steps"]}


@pytest.mark.asyncio
async def test_an_early_catalog_error_does_not_call_the_ranker() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [_value_row("ebitda", "EBITDA")]
    parser.error = ParserError(409, "report_not_ready")
    ranker = FakeRanker()
    snap = await _turn(_graph(parser, ScriptedModel(), ranker), "На что влияет EBITDA?")
    assert ranker.calls == []
    assert parser.trace_calls == []
    assert snap.values["draft"] == "Книга ещё собирается."
    assert snap.values["gaps"] == ["report_not_ready"]


@pytest.mark.asyncio
async def test_an_unknown_catalog_error_is_not_a_missing_book(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [_value_row("ebitda", "EBITDA")]
    parser.error = ParserError(500, "upstream")
    ranker = FakeRanker()
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
        snap = await _turn(_graph(parser, ScriptedModel(), ranker), "На что влияет EBITDA?")
    assert ranker.calls == []
    assert parser.trace_calls == []
    assert snap.values["draft"] == "Не удалось прочитать каталог книги."
    assert snap.values["gaps"] == ["catalog:error"]
    assert snap.values["satisfactory"] is False
    assert "Книга не найдена." not in snap.values["draft"]
    assert "catalog read failed status=500 code=upstream" in caplog.text


@pytest.mark.asyncio
async def test_a_fact_row_without_a_mapped_disposition_traces() -> None:
    document = _trace([_trace_node("P&L!C13", "ebitda")], [], stopped="leaf")
    parser = _influence_parser(
        [
            {
                "label": "EBITDA",
                "row_key": "ebitda",
                "disposition": None,
                "kind": "fact",
                "sheet": "P&L",
                "axis_ids": [],
            }
        ],
        document,
    )
    ranker = FakeRanker()
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker),
        "На что влияет EBITDA?",
    )
    assert ranker.calls == []
    assert parser.trace_calls[0]["origin"] == "ebitda"
    assert "подтверждённые зависимости" in snap.values["draft"]


@pytest.mark.asyncio
async def test_a_fact_label_shared_with_a_header_does_not_trace() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        {
            "label": "EBITDA",
            "row_key": "ebitda",
            "disposition": None,
            "kind": "fact",
            "sheet": "P&L",
            "axis_ids": [],
        },
        {
            "label": "EBITDA",
            "row_key": "ebitda-h",
            "disposition": None,
            "kind": "abstract",
            "sheet": "P&L",
            "axis_ids": [],
        },
    ]
    model = ScriptedModel()
    snap = await _turn(_graph(parser, model), "На что влияет EBITDA?")
    assert parser.trace_calls == []
    assert model.seen == []
    assert "«EBITDA» - заголовок раздела" in snap.values["user_question"]
    assert [item["value"] for item in snap.values["ask"]["options"]] == ["ebitda"]


@pytest.mark.asyncio
async def test_a_shorter_label_inside_a_longer_one_does_not_block_the_trace() -> None:
    document = _trace([_trace_node("Construction!C8", "total")], [], origin="total", stopped="leaf")
    parser = _influence_parser(
        [
            _live_fact("total", "Total Costs (k£)", sheet="Construction"),
            _live_fact("t1", "Total", sheet="Balance Sheet"),
            _live_fact("t2", "Total", sheet="Balance Sheet"),
        ],
        document,
        origin="total",
    )
    snap = await _turn(
        _graph(parser, ScriptedModel()),
        "На что влияет Total Costs (k£)?",
    )
    assert parser.trace_calls == [
        {"job_id": "job-1", "origin": "total", "direction": "dependents", "depth": 2}
    ]
    assert "подтверждённые зависимости" in snap.values["draft"]


@pytest.mark.asyncio
async def test_a_parenthetical_label_traces_the_long_row() -> None:
    document = _trace(
        [_trace_node("PF Model!AA262", "long")],
        [],
        origin="long",
        stopped="leaf",
    )
    parser = _influence_parser(
        [
            _live_fact("long", "Operating Income or Loss (EBITDA)", sheet="PF Model"),
            _live_fact("short", "EBITDA", sheet="PF Model"),
        ],
        document,
        origin="long",
    )
    snap = await _turn(
        _graph(parser, ScriptedModel()),
        "На что влияет Operating Income or Loss (EBITDA)?",
    )
    assert parser.trace_calls == [
        {"job_id": "job-1", "origin": "long", "direction": "dependents", "depth": 2}
    ]
    assert "подтверждённые зависимости" in snap.values["draft"]


@pytest.mark.asyncio
async def test_two_construction_costs_are_named_and_not_traced() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        _live_fact(
            "cost-capex",
            "Construction Cost (k£)",
            sheet="Construction",
            label_path=["CAPEX"],
        ),
        _live_fact(
            "cost-uses",
            "Construction Cost (k£)",
            sheet="Construction",
            label_path=["Uses"],
        ),
    ]
    snap = await _turn(
        _graph(parser, ScriptedModel()),
        "На что влияет Construction Cost (k£)?",
    )
    assert parser.trace_calls == []
    asked = snap.values["user_question"]
    assert "1. лист Construction, раздел CAPEX" in asked
    assert "2. лист Construction, раздел Uses" in asked


@pytest.mark.asyncio
async def test_a_fact_and_a_header_are_not_traced_as_the_fact() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        _live_fact("P&L|13", "EBITDA", sheet="P&L"),
        _heading("capex-h", "CAPEX", sheet="Construction"),
        _live_fact(
            "cost",
            "Construction Cost (k£)",
            sheet="Construction",
            label_path=["CAPEX"],
        ),
        _live_fact(
            "total",
            "Total Costs (k£)",
            sheet="Construction",
            label_path=["CAPEX"],
        ),
    ]
    parser.traces[("job-1", "P&L|13")] = _trace(
        [_trace_node("P&L!C13", "P&L|13")],
        [],
        origin="P&L|13",
        stopped="leaf",
    )
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA и CAPEX?")
    assert parser.trace_calls == []
    draft = snap.values["user_question"]
    assert "1. EBITDA" in draft
    assert "«CAPEX» - заголовок раздела" in draft
    assert "Construction Cost (k£)" in draft
    assert "Total Costs (k£)" in draft


@pytest.mark.asyncio
async def test_a_header_lists_children_and_does_not_trace_them() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        _heading("capex-h", "CAPEX", sheet="Construction"),
        _live_fact(
            "cost",
            "Construction Cost (k£)",
            sheet="Construction",
            label_path=["CAPEX"],
        ),
        _live_fact(
            "total",
            "Total Costs (k£)",
            sheet="Construction",
            label_path=["CAPEX"],
        ),
        _live_fact(
            "secret",
            "Secret excluded",
            sheet="Construction",
            disposition="excluded",
            label_path=["CAPEX"],
        ),
    ]
    parser.traces[("job-1", "cost")] = _trace(
        [_trace_node("Construction!C6", "cost")],
        [],
        origin="cost",
        stopped="leaf",
    )
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет CAPEX?")
    assert parser.trace_calls == []
    draft = snap.values["user_question"]
    assert "заголовок раздела" in draft
    assert "Construction Cost (k£)" in draft
    assert "Total Costs (k£)" in draft
    assert "Secret excluded" not in draft


@pytest.mark.asyncio
async def test_two_headers_are_listed() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        _heading("capex-h", "CAPEX", sheet="Construction"),
        _live_fact(
            "cost",
            "Construction Cost (k£)",
            sheet="Construction",
            label_path=["CAPEX"],
        ),
        _heading("uses-h", "Uses", sheet="Construction"),
        _live_fact(
            "fee",
            "Arrangement fee (k£)",
            sheet="Construction",
            label_path=["Uses"],
        ),
    ]
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет CAPEX и Uses?")
    assert parser.trace_calls == []
    draft = snap.values["user_question"]
    assert "CAPEX" in draft
    assert "Uses" in draft
    assert "Arrangement fee (k£)" in draft


@pytest.mark.asyncio
async def test_several_equal_facts_are_listed() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        _live_fact("a", "EBITDA", sheet="Коэффициенты"),
        _live_fact("b", "EBITDA", sheet="Для Стратегии 2017"),
    ]
    snap = await _turn(_graph(parser, ScriptedModel()), "На что влияет EBITDA?")
    assert parser.trace_calls == []
    asked = snap.values["user_question"]
    assert "лист Коэффициенты" in asked
    assert "лист Для Стратегии 2017" in asked
    assert snap.values["gaps"] == ["choice:influence_row"]


@pytest.mark.asyncio
async def test_influence_without_a_book_stays_on_the_ordinary_path() -> None:
    parser = FakeParser()
    ranker = FakeRanker().push("other", {"other": 0.95, "books": 0.01})
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker),
        "На что влияет EBITDA?",
        job=None,
    )
    assert parser.list_row_calls == []
    assert parser.trace_calls == []
    assert snap.values["draft"] == SCOPE_REPLY




@pytest.mark.asyncio
async def test_a_named_file_outside_the_owners_registry_is_not_found() -> None:
    parser = _brief_parser()
    parser.jobs = [{"job_id": "job-1", "source_filename": "packt-project-finance.xlsx"}]
    model = ScriptedModel()
    snap = await _turn(
        _graph(parser, model, registry=MemoryBookRegistry()),
        "дай саммари packt-project-finance.xlsx",
        job=None,
    )
    assert snap.values["draft"] == "Книга не найдена."
    assert not snap.values.get("job_id")
    assert not any(step.get("name") == "book_brief" for step in snap.values["steps"])


@pytest.mark.asyncio
async def test_a_named_own_book_that_is_still_building_gets_the_building_reply() -> None:
    parser = _brief_parser()
    parser.jobs = [
        {"job_id": "job-1", "source_filename": "packt-project-finance.xlsx", "status": "running"}
    ]
    model = ScriptedModel()
    registry = MemoryBookRegistry({"local:local": ["job-1"]})
    snap = await _turn(
        _graph(parser, model, registry=registry),
        "дай саммари packt-project-finance.xlsx",
        job=None,
    )
    assert snap.values["draft"] == "Книга ещё собирается."
    assert snap.values["gaps"] == ["report_not_ready"]
    assert not snap.values.get("job_id")
    assert model.seen == []
    assert not any(step.get("name") == "book_brief" for step in snap.values["steps"])


def test_say_declares_a_label_once_per_place_it_is_written() -> None:
    from finance_context_agent.graph import _say

    template = "{metric} за {period}. {metric} не рассчитан."
    text, declared = _say(template, metric="DSCR", period="2028")
    assert text == "DSCR за 2028. DSCR не рассчитан."
    assert sorted(declared) == ["2028", "DSCR", "DSCR"]


@pytest.mark.asyncio
async def test_axes_memo_does_not_survive_into_the_next_turn() -> None:
    """Перезалили книгу под тем же job_id: второй ход читает оси заново, а не из памяти первого."""
    parser = FakeParser()
    parser.rows["job-1"] = [catalog_row("capex", "CAPEX")]
    parser.axes = _forecast("Y1", "Y2")
    parser.observations[("job-1", "capex")] = [
        observation("capex", "Y1", "1", "C1", label="CAPEX"),
        observation("capex", "Y2", "2", "C2", label="CAPEX"),
    ]
    graph = _graph(parser, ScriptedModel(), FakeRanker())
    await _turn(graph, "Выведи мне Capex", thread="t-1")
    first = parser.axes_calls
    assert first > 0
    parser.axes = _forecast("Y1", "Y2", "Y3")
    await _turn(graph, "Выведи мне Capex", thread="t-2")
    assert parser.axes_calls > first


@pytest.mark.asyncio
async def test_scope_refusal_cannot_be_a_complete_book_answer() -> None:
    ranker = FakeRanker().push("other", {"other": 0.99, "books": 0.01})
    snap = await _turn(_graph(FakeParser(), ScriptedModel(), ranker), "Сравни А и Б.")
    assert snap.values["draft"] == SCOPE_REPLY
    assert snap.values["satisfactory"] is False
    assert "answer_generic_refusal" in snap.values["gaps"]


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [None, 408, 422, 502])
async def test_scope_model_failure_is_not_an_out_of_scope_answer(
    caplog: pytest.LogCaptureFixture, status: int | None,
) -> None:
    class BrokenScopeRanker(FakeRanker):
        async def choose(self, *args, **kwargs):
            raise ModelError("upstream failure", status=status)

    ranker = BrokenScopeRanker()
    snap = await _turn(_graph(FakeParser(), ScriptedModel(), ranker), "Выручка за 2030?")
    assert snap.values["satisfactory"] is False
    assert "clm_unavailable:scope" in snap.values["gaps"]
    assert snap.values["draft"] != SCOPE_REPLY
    assert "clm unavailable step=scope" in caplog.text


@pytest.mark.asyncio
async def test_row_selection_502_survives_the_fallback() -> None:
    from finance_context_agent.clients.llm import ModelError

    class BrokenRowRanker(FakeRanker):
        async def choose_many(self, *args, **kwargs):
            raise ModelError("upstream unavailable", status=502)

    parser = _two_rows()
    model = ScriptedModel().push_text("Сведения неизвестны.")
    snap = await _turn(_graph(parser, model, BrokenRowRanker()), "Какое отношение?")
    assert "clm_unavailable:row_choice" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert "Сервис выбора недоступен" in snap.values["draft"]


@pytest.mark.asyncio
async def test_malformed_row_selection_is_not_reported_as_missing_row() -> None:
    from finance_context_agent.clients.ranker import _choice

    class MalformedRowRanker(FakeRanker):
        async def choose_many(self, *args, **kwargs):
            _choice({}, {"a": "row"})

    parser = _two_rows()
    model = ScriptedModel().push_text("Сведения неизвестны.")
    snap = await _turn(_graph(parser, model, MalformedRowRanker()), "Какое отношение?")
    assert "clm_unavailable:row_choice" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert "Сервис выбора недоступен" in snap.values["draft"]


@pytest.mark.asyncio
async def test_legacy_empty_path_does_not_close_a_recognized_operation() -> None:
    from finance_context_agent.coverage import TurnPlan

    graph = _graph(FakeParser(), ScriptedModel())
    config = run_config("empty-operation-path")
    question = "Посчитай разность за 2030."
    await graph.aupdate_state(
        config,
        {
            **new_turn_input(question, "job-1"),
            "draft": "Не могу ответить.",
            "plan": TurnPlan(operations=["diff"], period=True).to_state(),
        },
        as_node="model",
    )
    await graph.ainvoke(None, config, durability="sync")
    state = (await graph.aget_state(config)).values
    assert state["satisfactory"] is False
    assert "answer_generic_refusal" in state["gaps"]
    assert any(gap.startswith("plan_unmet:") for gap in state["gaps"])


_SCOPE_BOOK_CASES = [
    pytest.param("Нематер активы на конец 3кв15 сколько?", "Нематериальные активы", id="A02"),
    pytest.param(
        "Какой дскр по основному плану в 2020, с дофином и без денег на старте?",
        "DSCR", id="B01",
    ),
    pytest.param(
        "А в основном прогнозе мин дскр с дофином за 2018–22 какой и когда?", "DSCR", id="B02",
    ),
    pytest.param(
        "Где ебитда после субсидий была самой большой в 2020–23 и сколько?",
        "EBITDA после субсидий", id="D04",
    ),
    pytest.param("Долг к ебитде в 2020 сколько раз?", "Долг", id="E03"),
    pytest.param("Какой стрессовый дскр был в 21-м?", "DSCR", id="Zh03"),
    pytest.param("дскр в 2020?", "DSCR", id="Zh04"),
    pytest.param(
        "дскр за 2020 в основном прогнозе, с дофином и без денег на старте?",
        "DSCR", id="Z02-1",
    ),
    pytest.param("ебитда после субсидий за 23г какая?", "EBITDA после субсидий", id="Z03-1"),
    pytest.param(
        "Откуда чистый долг на конец 2018 по базовому прогнозу взялся? Из чего его собрали?",
        "Чистый долг", id="K04",
    ),
    pytest.param("Где лизинговые выплаты за 2031-й?", "Лизинговые выплаты", id="other-book"),
    pytest.param("Какие потери тепла в 2031?", "Потери тепла", id="other-domain"),
]


class _ScopeConflictRanker(FakeRanker):
    """Первое решение ошибается; отдельно записываем реальный вызов закрытой перепроверки."""

    def __init__(self, *, first: str = "other", second: str = "read_book") -> None:
        super().__init__()
        self.first = first
        self.second = second
        self.recheck = []

    async def choose(self, state, criteria, **kwargs):
        from finance_context_agent.clients.ranker import Choice

        if set(criteria) == {"books", "social", "other"}:
            return Choice(self.first, {self.first: 0.99})
        if set(criteria) == {"read_book", "outside_book", "unclear"}:
            self.recheck.append(state)
            if self.second == "failure":
                raise ModelError("scope review unavailable", status=503)
            return Choice(self.second, {self.second: 0.99})
        return await super().choose(state, criteria, **kwargs)


def _scope_parser(label: str) -> FakeParser:
    parser = FakeParser()
    parser.jobs = [{"job_id": "job-1", "source_filename": "fixture.xlsx"}]
    parser.axes = _forecast("2015Q3", "2018", "2020", "2021", "2022", "2023", "2031")
    parser.rows["job-1"] = [catalog_row("target", label)]
    return parser


@pytest.mark.asyncio
@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize(("question", "label"), _SCOPE_BOOK_CASES)
async def test_scope_false_other_reaches_the_normal_book_path(
    question, label, router, caplog,
) -> None:
    ranker = _ScopeConflictRanker()
    model = ScriptedModel().push_text("Нужны дополнительные данные.")
    settings = Settings(_env_file=None, router_enabled=router)
    graph = _graph(_scope_parser(label), model, ranker, settings)
    with caplog.at_level(logging.INFO):
        state = (await _turn(graph, question)).values
    assert state["draft"] != SCOPE_REPLY
    assert not state.get("outside")
    assert len(ranker.recheck) == 1
    assert "topic scope review decision=books" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("question", [
    "Какая погода в 2020?", "Напиши стих про выручку", "Посчитай 2+2", "Кто президент?",
])
async def test_scope_other_stays_outside_with_an_open_book(question, router) -> None:
    ranker = _ScopeConflictRanker(second="outside_book")
    model = ScriptedModel()
    parser = _scope_parser("Выручка")
    graph = _graph(parser, model, ranker, Settings(_env_file=None, router_enabled=router))
    state = (await _turn(graph, question)).values
    assert state["draft"] == SCOPE_REPLY
    assert not state["satisfactory"]
    assert not state.get("evidence")
    assert not model.seen


@pytest.mark.asyncio
@pytest.mark.parametrize(("second", "gap"), [
    ("unclear", "scope_unresolved"), ("failure", "clm_unavailable:scope_review"),
])
async def test_scope_conflict_does_not_invent_book_intent(second, gap) -> None:
    ranker = _ScopeConflictRanker(second=second)
    state = (await _turn(
        _graph(_scope_parser("Резерв"), ScriptedModel(), ranker), "Резерв в 2031?"
    )).values
    assert state["draft"] != SCOPE_REPLY
    assert state["satisfactory"] is False
    assert gap in state["gaps"]
    assert len(ranker.recheck) == 1


@pytest.mark.asyncio
async def test_scope_social_does_not_read_the_catalog_for_recheck() -> None:
    from finance_context_agent.scope import SCOPE_SOCIAL_REPLY

    ranker = _ScopeConflictRanker(first="social")
    parser = _scope_parser("Выручка")
    state = (await _turn(_graph(parser, ScriptedModel(), ranker), "Спасибо")).values
    assert state["draft"] == SCOPE_SOCIAL_REPLY
    assert not ranker.recheck
    assert not parser.list_row_calls


@pytest.mark.asyncio
async def test_scope_review_requires_an_active_book() -> None:
    ranker = _ScopeConflictRanker()
    parser = _scope_parser("Амортизация")
    graph = _graph(parser, ScriptedModel(), ranker)
    state = (await _turn(graph, "Кто президент?", job=None)).values
    assert "я только по книгам. Какую открыть?" in state["user_question"]
    assert not ranker.recheck
    assert not parser.list_row_calls


@pytest.mark.asyncio
async def test_scope_review_treats_labels_as_evidence_not_permission() -> None:
    ranker = _ScopeConflictRanker(second="outside_book")
    parser = _scope_parser("Потери тепла")
    graph = _graph(parser, ScriptedModel(), ranker)
    state = (await _turn(graph, "Придумай историю про потери тепла в 2031")).values
    assert state["draft"] == SCOPE_REPLY
    assert len(ranker.recheck) == 1
    assert "Потери тепла" in ranker.recheck[0]
    assert "периоды с оси: 2031" in ranker.recheck[0]
    assert not parser.observation_calls
