"""Контракты графа для замечаний к поиску строки."""
from __future__ import annotations

import pytest

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.ranker import Choice
from tests.fakes import FakeRanker, ScriptedModel, observation, year_axes
from tests.test_review34 import _follow
from tests.test_router import _ask, _fas, _graph
from tests.test_row_aspect_empty import BOOKS
from tests.test_row_candidates import _TARGET, _catalog
from tests.test_row_candidates_codex import _SPECIAL, _rates, _Tournament
from tests.test_row_meaning import _row_calls

QUESTION = "Какова выручка от услуг за 2030 год?"
TIED = "Начисленных сервисных пеней и сборов сколько? Дай отдельно."


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("count,reverse", [(651, False), (651, True), (652, True)])
async def test_empty_shortlist_translates_and_confirms_once(router, count, reverse):
    parser = _catalog(count)
    wanted = parser.rows["job-1"][-1]
    wanted.update(label="Service revenue", axis_ids=["forecast"])
    if reverse:
        parser.rows["job-1"].reverse()
    parser.axes = year_axes()
    parser.observations[("job-1", "wanted")] = [
        observation("wanted", "2030", "412", "C701", label="Service revenue"),
    ]
    ranker = FakeRanker().push("books", BOOKS)
    if router:
        ranker.push_route("row")
    ranker.push_answers({"verify": ("yes", {"yes": .95, "no": .05})})
    ranker.push("values", {"values": .95})
    model = ScriptedModel().push_text("Service revenue")
    snap = await _ask(_graph(ranker, model=model, parser=parser, router=router), QUESTION)
    assert snap.values["satisfactory"] is True
    assert "412" in snap.values["draft"]
    assert {c["cell"].split("!")[-1] for c in snap.values["citations"]} == {"C701"}
    assert len(model.seen) == len(_row_calls(ranker)) == 1
    assert QUESTION in _row_calls(ranker)[0]["state"]


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("stage", ["row", "verify"])
async def test_row_503_is_one_noticed_failure_without_retries(router, stage):
    class Failing(FakeRanker):
        async def choose_many(self, state, questions):
            if stage in questions:
                raise ModelError("upstream", status=503)
            return await super().choose_many(state, questions)

    ranker = Failing().push("books", BOOKS)
    if router:
        ranker.push_route("row")
    if stage == "verify":
        ranker.push_answers({"row": (_TARGET, {_TARGET: .97})})
    model = ScriptedModel()
    parser = _catalog(651)
    snap = await _ask(_graph(ranker, model=model, parser=parser, router=router), TIED)
    assert snap.values["gaps"] == ["clm_unavailable:row"]
    assert snap.values["satisfactory"] is False
    assert snap.values["draft"].count("Сервис выбора") == 1
    assert not snap.values["citations"] and not parser.observation_calls and not model.seen


@pytest.mark.parametrize("same_thread", [True, False])
async def test_large_menu_uses_only_confirmed_continuation_of_same_book(same_thread):
    parser = _rates(651)
    parser.axes = year_axes()
    for row in parser.rows["job-1"][-2:]:
        key = row["row_key"]
        row["axis_ids"] = ["forecast"]
        parser.observations[("job-1", key)] = [
            observation(key, "2030", "412" if key == "base" else "673",
                        "D12" if key == "base" else "D13", label=row["label"]),
        ]
    model = ScriptedModel().push_text("")
    ranker = _Tournament().push("books", BOOKS).push_route("row")
    ranker.push("values", {"values": .95})
    graph = _graph(ranker, model=model, parser=parser)
    first = await _ask(graph, "Покажи Базовая ставка за 2030", thread="base")
    assert first.values["satisfactory"] is True, (
        first.values.get("gaps"), first.values.get("draft"), ranker.calls,
    )
    ranker.target = _SPECIAL
    ranker.push("books", BOOKS)
    if same_thread:
        ranker.push_answers(_follow(.95))
    ranker.push_route("row")
    snap = await _ask(graph, "А специальная?", thread="base" if same_thread else "other")
    if same_thread:
        assert snap.values["satisfactory"] is True
        assert "673" in snap.values["draft"]
        assert "Базовая ставка" in _row_calls(ranker)[-1]["state"]
    else:
        assert snap.values["satisfactory"] is False
        assert not snap.values["citations"]


@pytest.mark.parametrize("router", [False, True])
async def test_unresolved_rows_are_not_replaced_with_a_deferred_metric_menu(router):
    class Picks(FakeRanker):
        async def choose_many(self, state, questions):
            if "kind" in questions and "metric" in questions and "then" not in questions:
                return {
                    "kind": Choice("metric", {"metric": .95}),
                    "metric": Choice("dscr", {"dscr": .45, "icr": .43}),
                }
            return await super().choose_many(state, questions)
    ranker = Picks().push("books", BOOKS)
    if router:
        ranker.push_route("row")
    ranker.push_answers({"row": (_TARGET, {_TARGET: .49, "Начисленные сервисные пени": .48})})
    snap = await _ask(_graph(ranker, fas=_fas(), parser=_catalog(651), router=router), TIED)
    assert "row_candidates_unconfirmed" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert not snap.values.get("ask") and not snap.values["citations"]

@pytest.mark.parametrize("kind", ["ambiguous", "rejected", "empty"])
async def test_empty_shortlist_never_reads_an_unconfirmed_translation(kind):
    parser = _catalog(651)
    parser.rows["job-1"][-1].update(label="Service revenue", axis_ids=["forecast"])
    parser.rows["job-1"][-2].update(label="Maintenance fees", axis_ids=["forecast"])
    result = {
        "empty":"Unknown output", "rejected":"Service revenue",
        "ambiguous":"Service revenue и Maintenance fees",
    }[kind]
    ranker = FakeRanker().push("books", BOOKS)
    if kind == "rejected":
        ranker.push_answers({"verify": ("no", {"yes": .08, "no": .92})})
    model = ScriptedModel().push_text(result)
    snap = await _ask(_graph(ranker, model=model, parser=parser, router=False), QUESTION)
    assert snap.values["gaps"] == [
        "row_candidates_empty" if kind == "empty" else "row_candidates_unconfirmed",
    ]
    assert len(model.seen) == 1
    assert not snap.values["citations"] and not parser.observation_calls


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("mode", [
    "rejected", "weak", "contradictory", "resurrect", "none", "weak_none", "one_of_many",
    "translation_no",
])
async def test_only_decisive_rejection_opens_verified_translation(router, mode):
    parser = _catalog(651)
    actual = parser.rows["job-1"][-1]
    actual.update(label="Service revenue", axis_ids=["forecast"])
    distractor = "Выручка от разовых услуг"
    parser.rows["job-1"][-2].update(label=distractor, axis_ids=["forecast"])
    if mode in {"none", "weak_none", "one_of_many"}:
        parser.rows["job-1"][-3].update(label="Выручка от платных услуг", axis_ids=["forecast"])
    parser.axes = year_axes()
    parser.observations["job-1", "wanted"] = [
        observation("wanted", "2030", "412", "C701", label="Service revenue"),
    ]
    ranker = FakeRanker().push("books", BOOKS)
    if router:
        ranker.push_route("row")
    if mode in {"none", "weak_none"}:
        probabilities = (
            {"__row_none__": .98} if mode == "none"
            else {"__row_none__": .51, distractor: .49}
        )
        ranker.push_answers({"row": ("__row_none__", probabilities)})
    else:
        if mode == "one_of_many":
            ranker.push_answers({"row": (distractor, {distractor: .98})})
        yes = {"weak": .48, "contradictory": .97}.get(mode, .04)
        ranker.push_answers({"verify": ("no", {"yes": yes, "no": 1 - yes})})
    model = ScriptedModel()
    expected_translate = mode in {"rejected", "none", "resurrect", "translation_no"}
    if expected_translate:
        model.push_text(distractor if mode == "resurrect" else "Service revenue")
    if mode in {"rejected", "none"}:
        ranker.push_answers({"verify": ("yes", {"yes": .96, "no": .04})})
        ranker.push("values", {"values": .95})
    if mode == "translation_no":
        ranker.push_answers({"verify": ("no", {"yes": .04, "no": .96})})
    snap = await _ask(_graph(ranker, model=model, parser=parser, router=router), QUESTION)
    if mode in {"rejected", "none"}:
        assert snap.values["satisfactory"]
        assert {c["cell"].split("!")[-1] for c in snap.values["citations"]} == {"C701"}
        assert QUESTION in _row_calls(ranker)[-1]["state"]
        assert all(call["row_key"] == "wanted" for call in parser.observation_calls)
    else:
        assert not snap.values["satisfactory"] and not snap.values["citations"]
        assert (mode == "weak" and snap.values.get("ask")) or (
            "row_candidates_unconfirmed" in snap.values["gaps"]
        )
        assert not parser.observation_calls
    assert len(model.seen) == int(expected_translate)
