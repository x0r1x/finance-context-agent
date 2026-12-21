"""Проверки незакрытых классов пилота на других каталогах."""
import pytest
from langgraph.types import Command

from finance_context_agent.clients.ranker import Choice
from finance_context_agent.settings import Settings
from finance_context_agent.turn import run_config
from tests.fakes import ScriptedModel, catalog_row
from tests.test_coefficient_rows import Choices, _book
from tests.test_graph import _graph, _turn


class Definitions(Choices):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.clm_menus = []

    async def choose_many(self, state, questions):
        self.clm_menus.append(tuple(questions))
        if "series_scope" in questions:
            return {"series_scope": Choice("unclear", {"unclear": .99})}
        if "series_definition" in questions:
            _, menu = questions["series_definition"]
            if self.mode == "none":
                winner = "clarify"
            elif self.mode == "table":
                winner = "table"
            else:
                winner = next(k for k, v in menu.items() if k != "table" and "PLX план" in v)
            return {"series_definition": Choice(winner, {winner: .99})}
        if questions and all(n.startswith("variant_") for n in questions) and self.mode == "table":
            return {k: Choice("unclear", {"unclear": .99}) for k in questions}
        return await super().choose_many(state, questions)


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("mode", ["chosen", "none", "table", "minimum"])
async def test_mixed_family_clm_resolves_definition_not_representation(router, reverse, mode):
    p = _book()
    p.rows["job-1"].append(catalog_row(
        "План|10|annual", "Сценарий 4", sheet="План", axis=["annual"],
        kind="fact", label_path=["Матрица стрессов", "PLX по режимам"],
    ))
    if reverse:
        p.rows["job-1"].reverse()
    ranker = Definitions(mode)
    g = _graph(p, ScriptedModel(), ranker, Settings(router_enabled=router))
    q = {
        "chosen": "Какой PLX в плане за 2031?",
        "none": "Какой PLX за 2031?",
        "table": "Какой PLX в сценарии 4 за 2031?",
        "minimum": "Минимум PLX план за 2031–2033? В каком году минимум?",
    }[mode]
    answer = (await _turn(g, q)).values
    success = mode in {"chosen", "minimum"}
    assert answer["satisfactory"] is success
    assert ("series_definition",) in ranker.clm_menus
    assert not any("series_scope" in c for c in ranker.clm_menus)
    if mode == "minimum":
        assert "2031, 2032" in answer["draft"]
        assert {c["cell"] for c in answer["citations"]} == {"D4", "E4", "F4"}
    elif success:
        assert {c["cell"] for c in answer["citations"]} == {"D4"}
        assert not any(n.startswith("variant_") for c in ranker.clm_menus for n in c)
    elif mode == "none":
        assert not answer["citations"]
        asked = answer["user_question"]
        assert "PLX план" in asked and "PLX резерв" in asked
        assert "сценари" in asked and "Сценарий 4" not in asked
        await g.ainvoke(Command(resume="PLX план"), run_config("thread-1"), durability="sync")
        answer = (await g.aget_state(run_config("thread-1"))).values
        assert {c["cell"] for c in answer["citations"]} == {"D4"}
        assert answer["satisfactory"] is True
    else:
        assert not answer["citations"] and ("variant_0",) in ranker.clm_menus
