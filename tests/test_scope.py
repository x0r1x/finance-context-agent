import pytest

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.scope import outside
from tests.fakes import FakeTopic


@pytest.mark.asyncio
async def test_a_clear_gap_is_outside() -> None:
    topic = FakeTopic([0.2, 0.5])
    assert await outside(topic, "Расскажи 2+2", "", "", margin=0.15) is True


@pytest.mark.asyncio
async def test_a_tie_stays_inside() -> None:
    topic = FakeTopic([0.5, 0.55])
    assert await outside(topic, "Сделай саммари", "", "", margin=0.15) is False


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