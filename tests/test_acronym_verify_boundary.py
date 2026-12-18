"""Проверка предмета и исключение отвергнутой подписи при запасном поиске."""
import pytest

from finance_context_agent.clients.ranker import Choice
from finance_context_agent.settings import Settings
from tests.fakes import FakeParser, ScriptedModel
from tests.test_graph import _graph, _turn
from tests.test_row_aspect_empty import _fact
from tests.test_row_windows import WindowChoices


class RefuseFirst(WindowChoices):
    def __init__(self):
        super().__init__("additive")
        self.pools = []
        self.verify_states = []

    async def choose_many(self, state, questions):
        if questions and all(n == "row" or n.startswith("row_") for n in questions):
            self.pools.append(set().union(*(set(opts) for _, opts in questions.values())))
            result = {}
            for n, (_, opts) in questions.items():
                k = next((name for name in opts if "после страхования" in name), next(iter(opts)))
                result[n] = Choice(k, {k: .99})
            return result
        if set(questions) == {"verify"}:
            self.verify_states.append((state, questions["verify"][0]))
            k = "no"
            return {"verify": Choice(k, {k: .95, "yes": .05})}
        return await super().choose_many(state, questions)


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("size", [90, 660])
async def test_rejected_row_is_not_competing_in_the_expensive_pool(router, reverse, size):
    p = FakeParser()
    p.axes = [{"id": "axis", "grain": "year", "periods": [{"period_key": "2032"}]}]
    p.rows["job-1"] = [
        _fact("net", "PEL после страхования"), _fact("base", "PEL"),
        *(_fact(f"row-{i}", f"Услуга номер {i}") for i in range(size)),
    ]
    for row in p.rows["job-1"]:
        row["axis_ids"] = ["axis"]
    if reverse:
        p.rows["job-1"].reverse()
    ranker = RefuseFirst()
    g = _graph(p, ScriptedModel(), ranker, Settings(router_enabled=router))
    answer = (await _turn(g, "Пел после страхования за 2032?")).values
    assert "PEL после страхования" in ranker.pools[0]
    if size == 90:
        assert "PEL после страхования" not in ranker.pools[1]
        assert "PEL" in ranker.pools[1] and "Услуга номер 89" in ranker.pools[1]
    else:
        assert len(ranker.pools) == 1
        assert not answer["ask"] and "row_candidates_unconfirmed" in answer["gaps"]
    assert "2032" in ranker.verify_states[0][0]
    assert "не обязана повторять" in ranker.verify_states[0][1]
    assert not answer["satisfactory"] and not answer["citations"]
