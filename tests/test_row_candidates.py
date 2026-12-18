"""Граница меню поиска строки проверяется на независимых синтетических каталогах."""

from __future__ import annotations

import pytest

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.ranker import MAX_OPTIONS
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.turn import new_turn_input, run_config
from tests.fakes import FakeParser, FakeRanker, ScriptedModel, observation, year_axes
from tests.test_graph import _graph, _turn
from tests.test_row_aspect_empty import BOOKS, _context, _fact, _gaps
from tests.test_row_meaning import _pick, _ranker, _row_calls

_TARGET = "Начисленные сервисные сборы"


def _catalog(count: int, *, duplicate: bool = False) -> FakeParser:
    parser = FakeParser()
    rows = [_fact(f"n{i}", f"Оснастка инвентарного поста {i:04d}") for i in range(count - 2)]
    rows += [_fact("other", "Начисленные сервисные пени"), _fact("wanted", _TARGET)]
    if duplicate:
        twin = _fact("twin", _TARGET)
        twin["sheet"] = "Archive"
        rows.append(twin)
    parser.rows["job-1"] = rows
    parser.context = _context("wanted", _TARGET, "412")
    return parser


@pytest.mark.parametrize("count", [651, 732])
@pytest.mark.parametrize(
    "question",
    ["У начисленных сервисных сборов какая величина?", "По сборам сервисным начисленным что есть?"],
)
async def test_candidate_at_end_is_presented_in_one_menu(count: int, question: str) -> None:
    ranker = _ranker(_TARGET, 0.9)
    snap = await _turn(_graph(_catalog(count), ScriptedModel(), ranker), question)
    pick, verify = _row_calls(ranker)
    options = pick["questions"]["row"]
    assert _TARGET in options
    assert "Начисленные сервисные пени" in options
    assert not any("инвентарного" in key for key in options)
    assert len(options) <= MAX_OPTIONS
    assert "verify" in verify["questions"]
    assert "412" in snap.values["draft"]


async def test_duplicate_label_in_two_sheets_is_not_selected_by_order() -> None:
    ranker = _ranker(_TARGET, 0.9, values=False)
    snap = await _turn(
        _graph(_catalog(660, duplicate=True), ScriptedModel(), ranker),
        "Какая величина у начисленных сервисных сборов?",
    )
    pick = _row_calls(ranker)[0]["questions"]["row"]
    assert list(pick).count(_TARGET) == 1
    assert "Model" in pick[_TARGET] and "Archive" in pick[_TARGET]
    assert snap.next == ("ask_user",)
    assert not snap.values["citations"]


async def test_large_catalog_without_lexical_candidates_has_its_own_gap() -> None:
    ranker = _ranker(None)
    snap = await _turn(
        _graph(_catalog(651), ScriptedModel().push_text(""), ranker), "Какой коэффициент опыления?"
    )
    assert _row_calls(ranker) == []
    assert _gaps(snap) == ["row_candidates_empty"]
    assert snap.values["satisfactory"] is False


@pytest.mark.parametrize("count", [MAX_OPTIONS - 1, MAX_OPTIONS, MAX_OPTIONS + 1])
async def test_matching_labels_at_the_protocol_boundary(count: int) -> None:
    parser = FakeParser()
    labels = [f"Страховые взносы {i + 100}" for i in range(count)]
    parser.rows["job-1"] = [_fact(f"k{i}", label, ["forecast"]) for i, label in enumerate(labels)]
    target = f"k{count - 1}"
    parser.axes = year_axes()
    parser.observations[("job-1", target)] = [
        observation(target, "2030", "412", "C10", label=labels[-1])
    ]
    if count <= MAX_OPTIONS:
        ranker = _ranker(labels[-1], 0.9)
    else:
        ranker = FakeRanker().push("books", BOOKS)
        ranker.push_answers(
            {"row_1": (labels[0], {labels[0]: 0.9}), "row_2": (labels[-1], {labels[-1]: 0.9})}
        )
        ranker.push_answers(_pick(labels[-1]))
        ranker.push_answers({"verify": ("yes", {"yes": 0.9})}).push("values", {"values": 0.9})
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker), "Сколько страховых взносов за 2030 год?"
    )
    calls = _row_calls(ranker)
    if count <= MAX_OPTIONS:
        assert set(calls[0]["questions"]["row"]) == set(labels)
    else:
        assert set().union(*calls[0]["questions"].values()) == set(labels)
        assert set(calls[1]["questions"]["row"]) == {labels[0], labels[-1]}
    assert list(calls[-1]["questions"]) == ["verify"]
    assert "412" in snap.values["draft"]
    assert "row_choice_capacity" not in _gaps(snap)


async def test_only_candidate_can_be_rejected_by_clm() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        _fact(f"k{i}", f"Стеллаж инвентаризации {i}") for i in range(651)
    ] + [_fact("fx", "Курс USD")]
    ranker = _ranker(None, 0.1)
    snap = await _turn(
        _graph(parser, ScriptedModel().push_text(""), ranker), "Где данные по курсу USD?"
    )
    assert list(_row_calls(ranker)[0]["questions"]) == ["verify"]
    assert _gaps(snap) == ["row_candidates_unconfirmed"]
    assert not snap.values["citations"]


async def test_none_in_the_menu_does_not_read_an_unrelated_section() -> None:
    ranker = _ranker("__row_none__")
    snap = await _turn(
        _graph(_catalog(660), ScriptedModel().push_text(""), ranker),
        "У начисленных сервисных сборов какая величина?",
    )
    assert len(_row_calls(ranker)) == 1
    assert _gaps(snap) == ["row_candidates_unconfirmed"]
    assert not snap.values["citations"]


async def test_named_sheet_still_excludes_other_places() -> None:
    parser = _catalog(660, duplicate=True)
    ranker = _ranker(None, 0.9)
    parser.context = _context("twin", _TARGET, "412")
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker),
        "Какая величина у начисленных сервисных сборов на листе Archive?",
    )
    checks = _row_calls(ranker)
    assert len(checks) == 1
    assert list(checks[0]["questions"]) == ["verify"]
    assert snap.next != ("ask_user",)
    assert "412" in snap.values["draft"]

@pytest.mark.parametrize("stage", ["pick", "verify"])
async def test_failed_clm_does_not_translate_the_shortlist(stage: str) -> None:
    class FailingRowRanker(FakeRanker):
        async def choose_many(self, state, questions):
            if ("row" if stage == "pick" else "verify") in questions:
                raise ModelError("row service failed")
            return await super().choose_many(state, questions)

    ranker = FailingRowRanker().push("books", BOOKS)
    if stage == "verify":
        ranker.push_answers(_pick(_TARGET))
    snap = await _turn(
        _graph(_catalog(660), ScriptedModel().push_text(""), ranker),
        "У начисленных сервисных сборов какая величина?",
    )
    assert _gaps(snap) == ["clm_unavailable:row"]
    assert snap.values["satisfactory"] is False
    assert not snap.values["citations"]


async def test_a_tied_shortlist_does_not_confirm_one_part() -> None:
    ranker = _ranker(None).push_answers(
        {"row": (_TARGET, {_TARGET: 0.49, "Начисленные сервисные пени": 0.48})}
    )
    snap = await _turn(
        _graph(_catalog(660), ScriptedModel(), ranker),
        "Начисленных сервисных пеней и сборов сколько? Дай отдельно.",
    )
    assert not snap.values["citations"]
    assert _gaps(snap) == ["row_candidates_unconfirmed"]

async def test_complete_label_is_not_crowded_out_by_partial_matches() -> None:
    parser = _catalog(31)
    parser.rows["job-1"] = [
        _fact(f"n{i}", f"Начисленные сервисные пени {i+100}") for i in range(650)
    ] + [_fact("wanted", _TARGET)]
    ranker = _ranker(None, 0.9)
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker),
        "Какая величина у начисленных сервисных сборов?",
    )
    verify = _row_calls(ranker)[0]["questions"]["verify"]
    assert _TARGET in verify["yes"]
    assert "412" in snap.values["draft"]


async def test_an_explicit_no_cannot_be_a_sure_confirmation() -> None:
    ranker = _ranker(_TARGET).push_answers({"verify": ("no", {"yes": 0.8, "no": 0.2})})
    snap = await _turn(
        _graph(_catalog(660), ScriptedModel().push_text(""), ranker),
        "У начисленных сервисных сборов какая величина?",
    )
    assert _gaps(snap) == ["row_candidates_unconfirmed"]
    assert not snap.values["citations"]

async def test_same_book_repeat_does_not_reuse_another_users_choice() -> None:
    parser = _catalog(660)
    ranker = (
        FakeRanker().push("books", BOOKS).push_answers(_pick("__row_none__"))
        .push("books", BOOKS).push_answers(_pick(_TARGET))
        .push_answers({"verify": ("yes", {"yes": 0.9, "no": 0.1})})
        .push("values", {"values": 0.95})
        .push("books", BOOKS).push_answers(_pick("__row_none__"))
    )
    registry = MemoryBookRegistry(
        {owner_key("web", user): ["job-1"] for user in ("a", "b")}
    )
    graph = _graph(parser, ScriptedModel().push_text("").push_text(""), ranker, registry=registry)
    question = "Какая величина у начисленных сервисных сборов?"
    for user in ("a", "b", "a"):
        config = run_config(f"dialog-{user}", client="web", user_id=user)
        await graph.ainvoke(new_turn_input(question, "job-1"), config, durability="sync")
        snap = await graph.aget_state(config)
        if user == "a":
            assert _gaps(snap) == ["row_candidates_unconfirmed"]
        else:
            assert "412" in snap.values["draft"]
    assert sum("row" in call["questions"] for call in _row_calls(ranker)) == 3
