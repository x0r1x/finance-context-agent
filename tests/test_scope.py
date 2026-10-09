import pytest

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.scope import IN_SCOPE, outside
from tests.fakes import FakeTopic


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("score", "is_outside"),
    [(0.2, True), (0.5, False), (0, True), (1, False)],
)
async def test_one_score_uses_the_margin(score: float, is_outside: bool) -> None:
    topic = FakeTopic([score])
    assert await outside(topic, "Расскажи 2+2", "", "", margin=0.15) is is_outside
    assert topic.documents == [[IN_SCOPE]]


@pytest.mark.asyncio
async def test_a_dead_reranker_stays_inside() -> None:
    topic = FakeTopic(error=ModelError("404", status=404))
    assert (
        await outside(topic, "Какой EBITDA?", "packt.xlsx", "Книга открыта.", margin=0.15)
        is False
    )


@pytest.mark.asyncio
async def test_a_short_score_list_stays_inside() -> None:
    topic = FakeTopic([])
    assert await outside(topic, "привет", "", "", margin=0.15) is False


@pytest.mark.asyncio
async def test_an_unparsed_score_stays_inside() -> None:
    topic = FakeTopic(none=True)
    assert await outside(topic, "привет", "", "", margin=0.15) is False


def test_a_promise_asks_for_the_tool() -> None:
    from finance_context_agent.scope import needs_tool_reminder

    assert needs_tool_reminder("Сделаю саммари по книге.", book_name="") is True
    assert needs_tool_reminder("Открываю книгу.", book_name="") is True
    assert needs_tool_reminder(
        "Я могу показать тебе список. Сейчас вызову инструмент.",
        book_name="",
    ) is True
    assert needs_tool_reminder("Здравствуйте.", book_name="packt.xlsx") is False
    asked = needs_tool_reminder("К каким данным вы обращаетесь?", book_name="packt.xlsx")
    assert asked is True
    assert needs_tool_reminder("К каким данным вы обращаетесь?", book_name="") is False
