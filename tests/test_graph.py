import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.graph import build_graph
from finance_context_agent.prompts import system_prompt
from finance_context_agent.settings import Settings
from finance_context_agent.turn import new_turn_input, run_config
from tests.fakes import FakeParser, FakeTopic, ScriptedModel, observation


def _graph(parser: FakeParser, model: ScriptedModel, topic: FakeTopic | None = None) -> object:
    return build_graph(parser, model, InMemorySaver(), Settings(_env_file=None), topic=topic)


async def _turn(graph, question: str, thread: str = "thread-1", job: str | None = "job-1"):
    await graph.ainvoke(new_turn_input(question, job), run_config(thread), durability="sync")
    return await graph.aget_state(run_config(thread))


@pytest.mark.asyncio
async def test_a_greeting_is_a_sentence() -> None:
    model = ScriptedModel().push_text("Здравствуйте. Работаю с готовыми книгами.")
    snap = await _turn(_graph(FakeParser(), model), "Здравствуйте")
    text = snap.values["draft"]
    assert text == "Здравствуйте. Работаю с готовыми книгами."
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
    topic = FakeTopic([0.1, 0.9])
    snap = await _turn(_graph(FakeParser(), model, topic), "Расскажи 2+2", job=None)
    assert model.seen == []
    text = snap.values["draft"]
    assert "4" not in text
    assert "Подтверждённого числа" not in text
    assert "готовые книги" in text


@pytest.mark.asyncio
async def test_a_summary_paraphrase_reaches_the_model() -> None:
    model = ScriptedModel().push_text("Кратко: в книге есть долг.")
    topic = FakeTopic([0.7, 0.2])
    snap = await _turn(_graph(FakeParser(), model, topic), "кратко перескажи модель", job=None)
    assert model.seen
    assert "Кратко" in snap.values["draft"]
    assert "готовые книги" not in snap.values["draft"]


@pytest.mark.asyncio
async def test_a_dead_topic_service_still_calls_the_model() -> None:
    from finance_context_agent.clients.llm import ModelError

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
    graph = _graph(parser, model, topic)
    first = await _turn(graph, "открой packt-project-finance.xlsx", job=None)
    assert first.values["book_name"] == "packt-project-finance.xlsx"
    second = await _turn(graph, "какие лейблы", job=None)
    system = model.seen[-1]["messages"][0]["content"]
    assert "packt-project-finance.xlsx" in system
    assert "Книга packt-project-finance.xlsx открыта." in system
    assert "какую книгу" not in second.values["draft"].casefold()
    assert "packt-project-finance.xlsx" in topic.queries[-1]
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
        .push_text("Есть packt-project-finance.xlsx и rvi-project-finance.xlsx.")
    )
    snap = await _turn(_graph(parser, model), "какие эксели есть?", job=None)
    text = snap.values["draft"]
    assert "packt-project-finance.xlsx" in text
    assert "rvi-project-finance.xlsx" in text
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
    assert text == "packt-project-finance.xlsx, rvi-project-finance.xlsx"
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
    model = (
        ScriptedModel()
        .push_tools(
            [{"name": "open_book", "arguments": {"filename": "packt-project-finance.xlsx"}}]
        )
        .push_text("Я открываю packt-project-finance.xlsx.")
        .push_tools([{"name": "book_brief", "arguments": {}}])
        .push_text("Долг начинается с 2.")
    )
    snap = await _turn(_graph(parser, model), "дай краткое саммари packt-project-finance.xlsx")
    assert any(step["name"] == "book_brief" for step in snap.values["steps"])
    assert "открываю" not in snap.values["draft"].casefold()
    reminded = model.seen[-2]["messages"]
    assert any("book_brief" in str(item.get("content")) for item in reminded)


@pytest.mark.asyncio
async def test_a_second_opening_line_does_not_loop() -> None:
    parser = _brief_parser()
    parser.jobs = [{"job_id": "job-1", "source_filename": "packt-project-finance.xlsx"}]
    model = (
        ScriptedModel()
        .push_tools(
            [{"name": "open_book", "arguments": {"filename": "packt-project-finance.xlsx"}}]
        )
        .push_text("Я открываю packt-project-finance.xlsx.")
        .push_text("Я открываю packt-project-finance.xlsx.")
    )
    snap = await _turn(_graph(parser, model), "дай краткое саммари packt-project-finance.xlsx")
    assert len(model.seen) == 3
    assert not any(step.get("name") == "book_brief" for step in snap.values["steps"])
    assert "открываю" in snap.values["draft"].casefold()


@pytest.mark.asyncio
async def test_the_offer_is_removed_from_a_greeting() -> None:
    model = ScriptedModel().push_text(
        "Привет! Я работаю с готовыми книгами. Чем могу помочь?"
    )
    snap = await _turn(_graph(FakeParser(), model), "привет", job=None)
    assert snap.values["draft"] == "Привет! Я работаю с готовыми книгами."
    assert not any(step.get("kind") == "tool" for step in snap.values["steps"])
