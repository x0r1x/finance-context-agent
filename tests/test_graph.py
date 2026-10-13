import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.graph import build_graph
from finance_context_agent.prompts import system_prompt
from finance_context_agent.select import heading_named, labels_named, markdown_table, summary_text
from finance_context_agent.settings import Settings
from finance_context_agent.turn import new_turn_input, run_config
from tests.fakes import (
    FakeParser,
    FakeRanker,
    FakeTopic,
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
    topic: FakeTopic | None = None,
    ranker: FakeRanker | None = None,
) -> object:
    return build_graph(
        parser,
        model,
        InMemorySaver(),
        Settings(_env_file=None),
        topic=topic,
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
    assert "packt-project-finance.xlsx" in snap.values["draft"]
    assert "rvi-project-finance.xlsx" in snap.values["draft"]
    assert [step["name"] for step in snap.values["steps"] if step["kind"] == "tool"] == [
        "list_books"
    ]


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
    snap = await _turn(_graph(parser, model), "Посчитай отношение EBITDA в Y10 к EBITDA в Y5.")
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
    topic = FakeTopic()
    ranker = FakeRanker().push("other", {"other": 0.90, "books": 0.05})
    snap = await _turn(
        _graph(FakeParser(), model, topic, ranker), "Расскажи 2+2", job=None
    )
    assert model.seen == []
    assert topic.documents == []
    text = snap.values["draft"]
    assert "4" not in text
    assert "Подтверждённого числа" not in text
    assert "готовые книги" in text


@pytest.mark.asyncio
async def test_a_summary_paraphrase_reaches_the_model() -> None:
    model = ScriptedModel().push_text("Кратко: в книге есть долг.")
    topic = FakeTopic([1])
    snap = await _turn(_graph(FakeParser(), model, topic), "кратко перескажи модель", job=None)
    assert model.seen
    assert "Кратко" in snap.values["draft"]
    assert "готовые книги" not in snap.values["draft"]


@pytest.mark.asyncio
async def test_a_dead_topic_service_still_calls_the_model() -> None:
    model = ScriptedModel().push_text("Сначала прочитаю EBITDA.")
    topic = FakeTopic(error=ModelError("404", status=404))
    snap = await _turn(_graph(FakeParser(), model, topic), "Какой EBITDA?", job=None)
    assert model.seen
    assert snap.values["draft"] == "Сначала прочитаю EBITDA."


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
    topic = FakeTopic()
    ranker = FakeRanker()
    graph = _graph(parser, model, topic, ranker)
    first = await _turn(graph, "открой packt-project-finance.xlsx", job=None)
    assert first.values["book_name"] == "packt-project-finance.xlsx"
    second = await _turn(graph, "какие лейблы", job=None)
    system = model.seen[-1]["messages"][0]["content"]
    assert "packt-project-finance.xlsx" in system
    assert "Книга packt-project-finance.xlsx открыта." in system
    assert "какую книгу" not in second.values["draft"].casefold()
    assert "packt-project-finance.xlsx" in ranker.calls[-1]["state"]
    assert topic.documents == []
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
    text = snap.values["draft"]
    assert "packt-project-finance.xlsx" in text
    assert "rvi-project-finance.xlsx" in text
    assert "source_filename" in text
    assert "| --- |" in text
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
    text = snap.values["draft"]
    assert text == (
        "| source_filename |\n"
        "| --- |\n"
        "| packt-project-finance.xlsx |\n"
        "| rvi-project-finance.xlsx |"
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
    topic = FakeTopic([1])
    ranker = FakeRanker()
    snap = await _turn(
        _graph(FakeParser(), model, topic, ranker),
        "привет",
        job=None,
    )
    assert model.seen
    assert "Привет" in snap.values["draft"]
    assert topic.documents == []
    assert set(ranker.calls[0]["criteria"]) == {"books", "other"}


@pytest.mark.asyncio
async def test_a_named_summary_follows_the_score() -> None:
    parser = _brief_parser()
    parser.jobs = [{"job_id": "job-1", "source_filename": "packt-project-finance.xlsx"}]
    model = ScriptedModel().push_text("В книге есть долг.")
    topic = FakeTopic([1])
    ranker = FakeRanker()
    snap = await _turn(
        _graph(parser, model, topic, ranker),
        "дай саммари по packt-project-finance.xlsx",
        job=None,
    )
    assert any(step["name"] == "book_brief" for step in snap.values["steps"])
    assert model.seen
    assert model.seen[0]["tools"] == []
    assert "2" in snap.values["draft"]
    assert set(ranker.calls[0]["criteria"]) == {"books", "other"}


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
        _graph(parser, model, FakeTopic([1]), ranker),
        "Какие книги есть?",
        job=None,
    )
    assert "packt-project-finance.xlsx" in snap.values["draft"]
    assert set(ranker.calls[0]["criteria"]) == {"books", "other"}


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
        _graph(parser, model, FakeTopic([1]), ranker),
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
async def test_a_ranker_error_on_several_files_names_them() -> None:
    parser = _brief_parser()
    parser.jobs = [
        {"job_id": "a", "source_filename": "packt-project-finance.xlsx"},
        {"job_id": "b", "source_filename": "rvi-project-finance.xlsx"},
    ]
    model = ScriptedModel()
    ranker = FakeRanker().fail()
    snap = await _turn(
        _graph(parser, model, FakeTopic([1]), ranker),
        "саммари project-finance.xlsx",
        job=None,
    )
    assert model.seen == []
    assert snap.values["draft"] == "packt-project-finance.xlsx, rvi-project-finance.xlsx"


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
    topic = FakeTopic([1])
    ranker = FakeRanker()
    snap = await _turn(
        _graph(parser, model, topic, ranker),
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
    assert topic.documents == []
    assert set(ranker.calls[0]["criteria"]) == {"books", "other"}
    assert len(ranker.calls) == 3


@pytest.mark.asyncio
async def test_a_question_without_a_catalog_label_stays_with_the_model() -> None:
    parser = _two_rows()
    model = ScriptedModel().push_text("Смотрю открытую книгу.")
    topic = FakeTopic()
    ranker = FakeRanker()
    snap = await _turn(
        _graph(parser, model, topic, ranker),
        "Какой показатель?",
    )
    assert parser.observation_calls == []
    assert parser.catalog_calls == []
    assert set(ranker.calls[0]["criteria"]) == {"books", "other"}
    assert len(ranker.calls) == 1
    assert snap.values["draft"] == _UNCLEAR


@pytest.mark.asyncio
async def test_a_missed_row_is_asked_without_a_number() -> None:
    parser = _two_rows()
    model = ScriptedModel().push_text("Смотрю открытую книгу.")
    topic = FakeTopic()
    ranker = FakeRanker()
    snap = await _turn(
        _graph(parser, model, topic, ranker),
        "Какой показатель?",
    )
    assert parser.observation_calls == []
    assert parser.catalog_calls == []
    assert snap.values["draft"] == _UNCLEAR


@pytest.mark.asyncio
async def test_a_ranker_error_on_a_row_asks_which_label() -> None:
    parser = _two_rows()
    model = ScriptedModel().push_text("Смотрю открытую книгу.")
    topic = FakeTopic()
    ranker = FakeRanker()
    snap = await _turn(
        _graph(parser, model, topic, ranker),
        "Какой показатель?",
    )
    assert topic.documents == []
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
        _graph(parser, model, FakeTopic([1]), FakeRanker()),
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
        _graph(parser, model, FakeTopic(), ranker),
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
    assert set(ranker.calls[0]["criteria"]) == {"books", "other"}


@pytest.mark.asyncio
async def test_a_question_without_the_label_does_not_read_cells() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [catalog_row("traffic", "Traffic Evolution")]
    model = ScriptedModel().push_text("Уточните строку.")
    snap = await _turn(
        _graph(parser, model, FakeTopic(), FakeRanker()),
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
        _graph(parser, model, FakeTopic(), ranker),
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
        _graph(parser, model, FakeTopic(), ranker),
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
    assert set(ranker.calls[0]["criteria"]) == {"books", "other"}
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
        _graph(parser, ScriptedModel(), FakeTopic(), FakeRanker()),
        "Выведи мне Capex",
    )
    draft = snap.values["draft"]
    assert [call["row_key"] for call in parser.observation_calls] == [
        "capex",
        "maint",
        "growth",
    ]
    assert draft == "не нашёл"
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
        _graph(parser, model, FakeTopic(), FakeRanker()),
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
        _graph(parser, ScriptedModel(), FakeTopic(), FakeRanker()),
        "выведи мне значения CAPEX по всему интервалу",
    )
    draft = snap.values["draft"]
    lengths = [len(call["period_ids"]) for call in parser.observation_calls]
    limits = [call["limit"] for call in parser.observation_calls]
    asked = {period for call in parser.observation_calls for period in call["period_ids"]}
    header = "| sheet | section | label | period_id | value | formula | sources |"
    assert lengths == [30, 30]
    assert limits == [30, 30]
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
        _graph(parser, ScriptedModel(), FakeTopic(), FakeRanker()),
        "выведи мне capex",
    )
    draft = snap.values["draft"]
    call = parser.observation_calls
    assert [item["period_ids"] for item in call] == [keys[:48], keys[48:]]
    assert [item["limit"] for item in call] == [48, 12]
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
        _graph(parser, ScriptedModel(), FakeTopic(), FakeRanker()),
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
    graph = _graph(parser, ScriptedModel(), FakeTopic(), FakeRanker())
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
    assert all(call["limit"] == 40 for call in yearly)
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
        _graph(_investment_parser(), ScriptedModel(), FakeTopic(), ranker),
        "Какая формула расчета Total Investment?",
        thread="formula",
    )
    draft = snap.values["draft"]
    assert "=F12+F13" in draft
    assert "Ratios" in draft
    assert "Project IRR" in draft
    assert "-82610" not in draft


@pytest.mark.asyncio
async def test_an_inputs_question_lists_labels_without_values() -> None:
    ranker = _ranker(
        ("structure", {"structure": 0.90, "values": 0.05, "reading": 0.02}),
        ("inputs", {"inputs": 0.90, "formula": 0.05, "adjustments": 0.02}),
    )
    snap = await _turn(
        _graph(_investment_parser(), ScriptedModel(), FakeTopic(), ranker),
        "Какие атрибуты участвуют в расчете Total Investment?",
        thread="inputs",
    )
    draft = snap.values["draft"]
    assert "Revenue" in draft
    assert "CAPEX" in draft
    assert "F12" in draft
    assert "F13" in draft
    assert "-82610" not in draft
    assert "15" not in draft


@pytest.mark.asyncio
async def test_adjustments_are_the_broken_periods_only() -> None:
    ranker = _ranker(
        ("structure", {"structure": 0.90, "values": 0.05, "reading": 0.02}),
        ("adjustments", {"adjustments": 0.90, "formula": 0.05, "inputs": 0.02}),
    )
    snap = await _turn(
        _graph(_investment_parser(), ScriptedModel(), FakeTopic(), ranker),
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
        _graph(_investment_parser(), ScriptedModel(), FakeTopic(), FakeRanker()),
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
        _graph(_investment_parser(), model, FakeTopic(), ranker),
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
        _graph(_investment_parser(), missed_model, FakeTopic(), _ranker()),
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
        _graph(parser, ScriptedModel(), FakeTopic(), FakeRanker()),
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
    graph = _graph(parser, model, FakeTopic(), FakeRanker())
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
        _graph(parser, ScriptedModel(), FakeTopic(), FakeRanker()),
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
        _graph(parser, ScriptedModel(), FakeTopic(), FakeRanker()),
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
        _graph(parser, model, FakeTopic(), ranker),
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


