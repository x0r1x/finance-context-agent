import pytest

from finance_context_agent import periods
from finance_context_agent.settings import Settings
from tests.fakes import FakeRanker, ScriptedModel
from tests.test_calendar_period import VALUES, _book
from tests.test_graph import _graph, _turn


@pytest.mark.parametrize(("question", "expected"), [
    ("остаток в 27-м?", "остаток в 2027?"),
    ("поступления за 27г", "поступления за 2027"),
    ("получено за 27ом", "получено за 2027"),
    ("продажи за 3кв27", "продажи за 3кв 2027"),
    ("продажи в третьем квартале 27", "продажи в третьем квартале 2027"),
    ("остаток в марте 27", "остаток в марте 2027"),
    ("поток с 27 по 29", "поток с 2027 по 2029"),
    ("поток с 2027 по 29", "поток с 2027 по 2029"),
    ("поток за 2027–29.", "поток за 2027–2029."),
    ("поток за 27–2029", "поток за 2027–2029"),
    ("поток по кварталам 27-го", "поток по кварталам 2027"),
    ("остаток на конец 27-го", "остаток на конец 2027"),
    ("поток за 30-й", "поток за 2030"),
    ("Поступления за 27-й и выплаты за 29-й", "Поступления за 2027 и выплаты за 2029"),
])
def test_short_year_is_bound_by_axis_without_losing_grain(question, expected):
    axes = [{"periods": [{"period_key": p} for p in ("2027Q1", "2029-03", "2028")]}]
    assert periods.bind_short_years(question, axes) == expected


def test_a_mixed_century_is_not_chosen_silently():
    axes = [{"periods": [{"period_key": "1927"}, {"period_key": "2027Q3"}]}]
    assert periods.bind_short_years("поток за 27-й", axes) is None
    assert periods.bind_short_years("поток за 27-й", []) is None


@pytest.mark.parametrize("question", [
    "сумма 27", "27%", "выбери 27", "сдвиг на 27 периодов", "A27", "Sheet!Q127",
    "возьми из архива-27.xlsx", "за 27 млн", "за 2027", "сумма выше 27",
])
def test_short_year_does_not_consume_unmarked_numbers(question):
    axes = [{"periods": [{"period_key": "2027"}]}]
    assert periods.bind_short_years(question, axes) == question


@pytest.mark.parametrize("router", [False, True])
async def test_quarter_abbreviation_reads_only_requested_cell(router):
    keys = [f"2022Q{q}" for q in range(1, 5)]
    parser = _book("Facts!r4", keys)
    ranker = FakeRanker().push("books", {"books": 0.96, "other": 0.01})
    if router:
        ranker.push_route("row")
    ranker.push("values", VALUES)
    graph = _graph(parser, ScriptedModel(), ranker, Settings(router_enabled=router))
    snap = await _turn(graph, "Чистая прибыль   за 3кв22?")
    assert parser.observation_calls[-1]["period_ids"] == ["2022Q3"]
    assert {citation["cell"] for citation in snap.values["citations"]} == {"A2"}
    assert snap.values["satisfactory"] is True


@pytest.mark.parametrize("router", [False, True])
async def test_new_short_period_replaces_old_period_after_confirmed_followup(router):
    parser = _book("Years!r4", ["2022", "2023"])
    ranker = FakeRanker().push("books", {"books": 0.96, "other": 0.01})
    if router:
        ranker.push_route("row")
    ranker.push("values", VALUES)
    graph = _graph(parser, ScriptedModel(), ranker, Settings(router_enabled=router))
    first = await _turn(graph, "Чистая прибыль за 2022")
    assert {citation["cell"] for citation in first.values["citations"]} == {"A0"}
    assert first.values["satisfactory"] is True
    ranker.push("books", {"books": 0.96, "other": 0.01}).push_answers(
        {"follow": ("yes", {"yes": 0.97, "no": 0.01})},
    )
    if router:
        ranker.push_route("row")
    ranker.push("values", VALUES)
    second = await _turn(graph, "А за 23-й?")
    assert parser.observation_calls[-1]["period_ids"] == ["2023"]
    assert {citation["cell"] for citation in second.values["citations"]} == {"A1"}
    assert second.values["satisfactory"] is True

@pytest.mark.parametrize("question", [
    "прибыль за 20-й месяц", "продажи в 22-м квартале",
    "итого в 20-й строке за 2025 год", "сколько на 21-м листе",
    "выручка за 2025 и 20-й месяц",
    "прибыль в 20-й и 21-й строках за 2025 год",
    "продажи в 21-м, 22-м и 23-м кварталах",
])
def test_an_ordinal_with_a_following_noun_is_not_a_short_year(question):
    axes = [{"periods": [{"period_key": "2025"}]}]
    assert periods.bind_short_years(question, axes) == question


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize(("question", "expected"), [
    ("Чистая прибыль в 20-й строке за 2025 год?", {"A1"}),
    ("Чистая прибыль в 20-й и 21-й строках за 2025 год?", {"A1"}),
    ("Чистая прибыль за 20-й месяц?", set()),
])
async def test_row_ordinal_does_not_add_a_year_to_the_graph(router, question, expected):
    parser = _book("Years!r4", ["2020", "2025"])
    parser.axes = [{"id": "Years!r4", "grain": "year", "periods": [
        {"period_key": period} for period in ("2020", "2025")
    ]}]
    ranker = FakeRanker().push("books", {"books": 0.96, "other": 0.01})
    if router:
        ranker.push_route("row")
    ranker.push("values", VALUES)
    graph = _graph(parser, ScriptedModel(), ranker, Settings(router_enabled=router))
    snap = await _turn(graph, question)
    assert {citation["cell"] for citation in snap.values["citations"]} == expected
    assert snap.values["satisfactory"] is bool(expected)
