"""Синтетические проверки трёх барьеров, без живых сервисов."""
import json

import httpx
import pytest

from finance_context_agent.clients.ranker import Choice, Margins, RankerClient
from finance_context_agent.settings import Settings
from tests.fakes import FakeParser, ScriptedModel, catalog_row
from tests.test_coefficient_rows import Choices, _book
from tests.test_graph import _graph, _turn
from tests.test_quarter_pair import cells
from tests.test_row_aspect_empty import _fact
from tests.test_row_windows import WindowChoices


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize(
    "mode", ["quarter", "ytd", "reject", "other", "unit", "no_reset", "missing", "scenario"],
)
async def test_window_wire_confirms_subject_separately_from_proved_role(router, mode):
    parser = FakeParser()
    parser.axes = [{
        "id": "axis", "sheet": "Доставка", "grain": "quarter",
        "periods": [{"period_key": p} for p in ("2034Q4", *(f"2035Q{i}" for i in range(1, 5)))],
    }]
    parser.rows["job-1"] = [
        catalog_row("23", "Перевозки", sheet="Доставка", axis=["axis"], kind="fact",
                    label_path=["Поквартальный транспорт"]),
        catalog_row("8", "Перевозки", sheet="Доставка", axis=["axis"], kind="fact",
                    label_path=["Годовой транспорт"]),
        catalog_row("35", "Перевозки", sheet="Доставка", axis=["axis"], kind="fact",
                    label_path=["Резервный вариант"]),
    ]
    parser.rows["job-1"][0]["has_formula"] = True
    q, c = cells()
    if mode == "unit":
        q[3]["unit"]["currency"] = "SEK"
    if mode == "no_reset":
        q[3]["formula"]["text"] = "=R[-15]C-R[-15]C[-1]"
    if mode == "missing":
        c.pop()
    if mode == "scenario":
        parser.rows["job-1"][1]["label_path"] = ["Бюджет"]
    parser.observations["job-1", "23"] = q
    parser.observations["job-1", "8"] = c
    bodies = []

    def respond(request):
        body = json.loads(request.content)
        bodies.append(body)
        choices = {}
        for name, descriptor in body["questions"].items():
            options = descriptor["criteria"]
            key = next((k for k in ("books", "values") if k in options), None)
            if name in {"kind", "then", "operation"}:
                key = "row" if name == "kind" else "none"
            if name == "verify":
                key = "no"
            if name == "window_source":
                key = "none"
            if name == "window_subject":
                key = "none" if mode == "reject" else "pair"
                if mode == "other":
                    key = next(k for k, v in options.items() if "Резервный вариант" in v)
            assert key in options, (name, options)
            choices[name] = {"choice": key, "probabilities": {key: .99}}
        return httpx.Response(200, json={"questions": choices})

    settings = Settings(router_enabled=router)
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
        ranker = RankerClient("http://mock.rank", "", "model", http,
                              margins=Margins.from_settings(settings))
        query = ("Перевозки с начала 2035 до конца 3 квартала?" if mode == "ytd"
                 else "Перевозки за 3 квартал 2035?")
        answer = (await _turn(_graph(parser, ScriptedModel(), ranker, settings), query)).values
    subject = [
        b["questions"]["window_subject"] for b in bodies if "window_subject" in b["questions"]
    ]
    if mode in {"quarter", "ytd", "reject", "other"}:
        assert len(subject) == 1
        assert {"pair", "none"} < set(subject[0]["criteria"])
        assert len(subject[0]["criteria"]) == 3
        assert "Резервный вариант" in str(subject[0]["criteria"])
        assert "O23" not in str(subject) and "O8" not in str(subject)
    else:
        assert not subject and any("window_source" in b["questions"] for b in bodies)
    assert answer["satisfactory"] is (mode in {"quarter", "ytd"})
    if mode in {"quarter", "ytd"}:
        wanted = "O8" if mode == "ytd" else "O23"
        assert {x["cell"].split("!")[-1] for x in answer["citations"]} == {wanted}
    else:
        assert not answer["citations"]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("reject", [False, True])
@pytest.mark.parametrize("question", [
    "пел плановый после страхованя", "после страхованя плановый пел",
])
async def test_large_row_menu_keeps_acronym_variants(reverse, reject, question):
    parser = FakeParser()
    rows = [_fact(f"noise-{i}", f"Услуга номер {i}") for i in range(90)]
    rows += [_fact("net", "PEL после страхования"), _fact("gross", "PEL")]
    parser.rows["job-1"] = rows[::-1] if reverse else rows
    class Echo(WindowChoices):
        def __init__(self):
            super().__init__("additive")
            self.row_menus = []

        async def choose_many(self, state, questions):
            if questions and all(name == "row" or name.startswith("row_") for name in questions):
                self.row_menus.append(questions)
                return {
                    name: Choice(key, {key: .99})
                    for name, (_, options) in questions.items()
                    for key in [(
                        "0" if reject and "0" in options else
                        next((k for k in options if "страхования" in k), next(iter(options)))
                    )]
                }
            if set(questions) == {"verify"}:
                return {"verify": Choice("yes", {"yes": .99, "no": .01})}
            return await super().choose_many(state, questions)

    ranker = Echo()
    await _turn(_graph(parser, ScriptedModel(), ranker), question)
    first = {name: options for name, (_, options) in ranker.row_menus[0].items()}
    assert set(first) == {"row"}
    assert {"PEL", "PEL после страхования"} <= set(first["row"])
    assert len(first["row"]) == 3  # Два разных варианта и возможность отказа.
    assert len(ranker.row_menus) == (3 if reject else 1)
    if reject:
        assert sum(len(v) for _, v in ranker.row_menus[1].values()) == 92


class ScopeEvidence(Choices):
    async def choose_many(self, text, questions):
        if "series_definition" in questions:
            prompt, criteria = questions["series_definition"]
            assert "PLX резерв" in " ".join(criteria.values()) and "Сценарий 4" in criteria["table"]
            assert "план" in prompt
            return {"series_definition": Choice("clarify", {"clarify": .99})}
        return await super().choose_many(text, questions)


@pytest.mark.parametrize("router", [False, True])
async def test_coefficient_scope_ambiguity_names_actual_book_variants(router):
    p = _book()
    p.rows["job-1"].append(catalog_row(
        "План|10|annual", "Сценарий 4", sheet="План", axis=["annual"],
        kind="fact", label_path=["Матрица стрессов", "PLX по режимам"],
    ))
    g = _graph(p, ScriptedModel(), ScopeEvidence(), Settings(router_enabled=router))
    answer = (await _turn(g, "Какой PLX в базовом плане за 2031?")).values
    assert not answer["satisfactory"] and not answer["citations"]
    assert "PLX резерв" in answer["draft"] and "Сценарий 4" not in answer["draft"]
