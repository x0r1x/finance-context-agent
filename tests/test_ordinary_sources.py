import pytest

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.settings import Settings
from tests.fakes import FakeRanker, ScriptedModel
from tests.test_calendar_period import _book
from tests.test_graph import _graph, _heading, _turn
from tests.test_row_aspect_empty import BOOKS, _fact
from tests.test_row_meaning import _VALUES, _gaps, _hotel, _row_calls, _verify


@pytest.mark.parametrize("translate", ["Occupancy rate", "Occupancy rate и Parking income, annual"])
async def test_failed_semantic_choice_never_authorizes_a_number_from_translation(translate):
    class OfflineRanker(FakeRanker):
        async def choose_many(self, state, questions):
            if "row" in questions:
                raise ModelError("503", status=503)
            return await super().choose_many(state, questions)

    ranker = OfflineRanker().push("books", BOOKS)
    snap = await _turn(
        _graph(_hotel(), ScriptedModel().push_text(translate), ranker),
        "загрузка отеля в стрессовом варианте",
    )
    assert snap.values["satisfactory"] is False
    assert "71" not in snap.values["draft"]
    assert not snap.values["citations"]
    assert "clm_unavailable:row_choice" in _gaps(snap)


async def test_over_capacity_uses_phrase_candidates_without_truncating_the_catalog():
    parser = _hotel()
    parser.rows["job-1"] = [
        *[_fact(f"k{i}", f"Statement {i} entry") for i in range(651)], *parser.rows["job-1"]
    ]
    ranker = FakeRanker().push("books", BOOKS)
    ranker.push_answers(_verify(0.94)).push("values", _VALUES)
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker),
        "Отобрази rate Occupancy",
    )
    assert "71" in snap.values["draft"]
    verify = _row_calls(ranker)[0]["questions"]["verify"]
    assert "Hotel KPIs" in verify["yes"]


@pytest.mark.parametrize("router", [False, True])
async def test_value_aspect_resolves_a_dual_without_reading_section_children(router):
    parser = _book("Years!r4", ["2022", "2023"])
    parser.rows["job-1"] += [
        _heading("head", "Чистая прибыль", sheet="Итоги"),
        _fact("child", "Доход дочерней компании"),
    ]
    ranker = FakeRanker().push("books", BOOKS)
    if router:
        ranker.push_route("row")
    ranker.push("values", _VALUES)
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker, Settings(router_enabled=router)),
        "Чистая прибыль за 2023",
    )
    assert snap.values["satisfactory"] is True
    assert {citation["cell"] for citation in snap.values["citations"]} == {"A1"}
    assert {call["row_key"] for call in parser.observation_calls} == {"np"}


async def test_capacity_cannot_be_bypassed_by_a_translation():
    parser = _hotel()
    parser.rows["job-1"] += [_fact(f"k{i}", f"Cargo transfer schedule {i}") for i in range(651)]
    ranker = FakeRanker().push("books", BOOKS)
    model = ScriptedModel().push_text("Occupancy rate")
    snap = await _turn(_graph(parser, model, ranker), "Cargo transfer schedule, please?")
    assert _gaps(snap) == ["row_choice_capacity"]
    assert snap.values["satisfactory"] is False
    assert not snap.values["citations"]
    assert "71" not in snap.values["draft"]
    assert not model.seen
