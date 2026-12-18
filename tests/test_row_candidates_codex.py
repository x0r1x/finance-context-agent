"""Проверки границ и контекста отбора строк после ревью #42."""

from __future__ import annotations

import pytest

from finance_context_agent.clients.ranker import MAX_OPTIONS, Choice
from finance_context_agent.select import rows_for_phrase
from tests.fakes import FakeParser, FakeRanker, ScriptedModel
from tests.test_graph import _graph, _turn
from tests.test_review34 import _follow
from tests.test_router import _ask as router_ask
from tests.test_router import _graph as router_graph
from tests.test_row_aspect_empty import BOOKS, _context, _fact, _gaps
from tests.test_row_meaning import _ranker, _row_calls

_BASE = "Базовая ставка"
_SPECIAL = "Специальная ставка"
_VALUES = {"values": 0.95}


class _Verifier(FakeRanker):
    def __init__(self, verdict: str = "yes") -> None:
        super().__init__()
        self.verdict = verdict

    async def choose_many(self, state, questions):
        if set(questions) in ({"verify"}, {"aspect"}):
            self.calls.append(
                {"state": state, "questions": {k: options for k, (_, options) in questions.items()}}
            )
            if "verify" in questions:
                return {"verify": Choice(self.verdict, {"yes": 0.9, "no": 0.1})}
            return {"aspect": Choice("values", _VALUES)}
        return await super().choose_many(state, questions)


class _Tournament(_Verifier):
    def __init__(self) -> None:
        super().__init__()
        self.target = _BASE
        self.row_stages: list[tuple[str, dict[str, dict[str, str]]]] = []

    async def choose_many(self, state, questions):
        if questions and all(name == "row" or name.startswith("row_") for name in questions):
            self.row_stages.append((state, {key: opt for key, (_, opt) in questions.items()}))
            out = {}
            for key, (_, options) in questions.items():
                winner = self.target if self.target in options else next(iter(options))
                out[key] = Choice(winner, {winner: 0.9})
            return out
        return await super().choose_many(state, questions)


def _rates(count: int) -> FakeParser:
    parser = FakeParser()
    parser.rows["job-1"] = [
        _fact(f"n{i}", f"Инвентарная позиция {i:04d}") for i in range(count - 2)
    ] + [_fact("base", _BASE), _fact("special", _SPECIAL)]
    parser.context = {
        "blocks": [
            {
                "rows": [
                    *_context("base", _BASE, "412")["blocks"][0]["rows"],
                    *_context("special", _SPECIAL, "673")["blocks"][0]["rows"],
                ]
            }
        ]
    }
    return parser


@pytest.mark.parametrize("count", [104, 650])
async def test_tournament_preserves_paraphrase_below_capacity(count: int) -> None:
    ranker = _Tournament().push("books", BOOKS)
    snap = await _turn(_graph(_rates(count), ScriptedModel(), ranker), "Под какой процент кредит?")
    assert len(ranker.row_stages) == 2
    assert _BASE in ranker.row_stages[1][1]["row"]
    assert sum(map(len, ranker.row_stages[0][1].values())) == count
    assert "412" in snap.values["draft"]


async def test_tournament_keeps_previous_turn_for_an_elliptic_question() -> None:
    ranker = _Tournament().push("books", BOOKS).push_route("row")
    graph = router_graph(ranker, parser=_rates(104))
    await router_ask(graph, "Покажи Базовая ставка")
    ranker.target = _SPECIAL
    ranker.push("books", BOOKS).push_answers(_follow(0.9)).push_route("row")
    snap = await router_ask(graph, "А специальная?")
    assert len(ranker.row_stages) == 2
    for state, _ in ranker.row_stages:
        assert "Покажи Базовая ставка" in state
        assert "А специальная?" in state
    assert _SPECIAL in ranker.row_stages[1][1]["row"]
    assert "Покажи Базовая ставка" in _row_calls(ranker)[-1]["state"]
    assert "673" in snap.values["draft"]


async def test_contradictory_no_in_small_catalog_never_reads_the_row() -> None:
    ranker = _Verifier("no").push("books", BOOKS)
    ranker.push_answers({"row": (_BASE, {_BASE: 0.9})})
    snap = await _turn(_graph(_rates(2), ScriptedModel(), ranker), "Под какой процент кредит?")
    assert _gaps(snap) == ["row_candidates_unconfirmed"]
    assert snap.values["satisfactory"] is False
    assert not snap.values["citations"]


@pytest.mark.parametrize("singleton", [True, False])
async def test_verify_shows_section_even_for_small_catalog(singleton: bool) -> None:
    parser = FakeParser()
    row = _fact("rate", "Ставка")
    row["label_path"] = ["Кредиты", "Ставка"]
    rows = [row] if singleton else [row, _fact("term", "Срок")]
    parser.rows["job-1"] = rows
    ranker = _ranker(None if singleton else "Ставка", 0.1)
    snap = await _turn(_graph(parser, ScriptedModel(), ranker), "Какой доход по депозитам?")
    assert _row_calls(ranker)[-1]["questions"]["verify"]["yes"] == (
        "Ответ — строка «Ставка (лист Model; раздел Кредиты)»."
    )
    assert not snap.values["citations"]


@pytest.mark.parametrize(
    "suffixes", [tuple(map(str, range(1, 28))), tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")]
)
def test_short_suffixes_do_not_bias_complete_candidates(suffixes: tuple[str, ...]) -> None:
    rows = [_fact(str(i), f"Страховые взносы {s}") for i, s in enumerate(suffixes)]
    phrase = "Какая величина у страховых взносов?"
    assert rows_for_phrase(phrase, rows, candidate_mode="all") == rows
    assert rows_for_phrase(phrase, rows, candidate_mode="complete") == []
    exact = f"{phrase} Номер {suffixes[-1]}"
    assert rows_for_phrase(exact, rows, candidate_mode="complete") == rows[-1:]


@pytest.mark.parametrize("count", [25, 26, 27])
async def test_narrowed_menu_boundary_counts_entire_candidate_family(count: int) -> None:
    labels = [f"Страховые взносы {i + 1}" for i in range(count)]
    parser = FakeParser()
    parser.rows["job-1"] = [_fact(f"k{i}", label) for i, label in enumerate(labels)] + [
        _fact(f"n{i}", f"Инвентарная позиция {i:04d}") for i in range(651 - count)
    ]
    ranker = _ranker("__row_none__" if count < MAX_OPTIONS else None)
    model = ScriptedModel()
    if count < MAX_OPTIONS:
        model.push_text("")
    snap = await _turn(_graph(parser, model, ranker), "Какая величина у страховых взносов?")
    assert len(model.seen) == int(count < MAX_OPTIONS)
    calls = _row_calls(ranker)
    if count < MAX_OPTIONS:
        assert set(calls[0]["questions"]["row"]) == {*labels, "__row_none__"}
        assert _gaps(snap) == ["row_candidates_unconfirmed"]
    else:
        assert calls == []
        assert _gaps(snap) == ["row_choice_capacity"]
    assert not snap.values["citations"]


@pytest.mark.parametrize(
    ("phrase", "noise"),
    [
        (
            "я про уровень вакантных площадей",
            ["Продажи продукта 1", "Прирост промышленного производства"],
        ),
        ("а при каком уровне вакантных площадей", ["Прибыль при продаже"]),
        ("уровень вакантных площадей за год", ["Годовой план годового бюджета"]),
    ],
)
def test_one_question_word_confirms_one_label_word(phrase: str, noise: list[str]) -> None:
    # Короткое слово вопроса («про», «при», «год») совпадает началом со многими словами
    # подписи; два слова подписи от одного слова вопроса — не два совпадения.
    rows = [_fact(str(i), label) for i, label in enumerate([*noise, "Уровень вакантных площадей"])]
    assert rows_for_phrase(phrase, rows, candidate_mode="all") == rows[-1:]
