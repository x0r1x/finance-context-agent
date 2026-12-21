import pytest

from finance_context_agent.clients.ranker import Margins
from finance_context_agent.scope import outside, topic_query
from finance_context_agent.settings import Settings
from tests.fakes import FakeRanker

_MARGINS = Margins.from_settings(Settings(_env_file=None))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("key", "probabilities", "is_outside"),
    [
        ("other", {"other": 0.90, "books": 0.05}, True),
        ("books", {"books": 0.90, "other": 0.05}, False),
        ("books", {"books": 0.60, "other": 0.50}, False),
        ("books", {"books": 0.10, "other": 0.10}, False),
    ],
)
async def test_only_a_clear_other_is_outside(
    key: str, probabilities: dict[str, float], is_outside: bool
) -> None:
    ranker = FakeRanker().push(key, probabilities)
    assert await outside(ranker, "Расскажи 2+2", "", "", margins=_MARGINS) is is_outside
    assert ranker.calls[0]["state"] == topic_query("Расскажи 2+2", "", "")
    assert set(ranker.calls[0]["criteria"]) == {"books", "social", "other"}
    assert ranker.calls[0]["ask_act"] is False
    assert ranker.calls[0]["ask_hold"] is False


@pytest.mark.asyncio
async def test_a_dead_ranker_stays_inside() -> None:
    ranker = FakeRanker().fail()
    outcome = await outside(
        ranker, "Какой EBITDA?", "packt.xlsx", "Книга открыта.", margins=_MARGINS
    )
    assert outcome is False


@pytest.mark.asyncio
async def test_a_missing_ranker_stays_inside() -> None:
    assert await outside(None, "привет", "", "", margins=_MARGINS) is False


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


@pytest.mark.asyncio
async def test_a_topic_choice_outside_the_closed_menu_is_not_trusted() -> None:
    from finance_context_agent.scope import ScopeChoice, classify_scope

    ranker = FakeRanker().push("values", {"values": 0.96})
    assert await classify_scope(
        ranker, "Выведи значение M17", "budget.xlsx", "", margins=_MARGINS,
    ) is ScopeChoice.UNDECIDED


async def test_a_huge_previous_answer_does_not_overflow_the_topic_request() -> None:
    """Предел CLM - 32 768 токенов: после таблицы на тысячи строк следующий вопрос падал."""
    from finance_context_agent.scope import PRIOR_CHARS

    prior = "Начало ответа. " + "| 1 | 2 |\n" * 50_000
    state = topic_query("А за 2019?", "Книга.xlsx", prior)
    assert len(state) < PRIOR_CHARS + 200
    assert state.startswith("А за 2019?\nОткрыта книга Книга.xlsx.")
    assert "Начало ответа." in state
    assert topic_query("А за 2019?", "", "Короткий.").endswith("Прошлый ответ: Короткий.")
