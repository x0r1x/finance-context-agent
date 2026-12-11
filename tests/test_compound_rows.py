"""Контракт позиционных частей строки до исполнения запроса."""
from types import SimpleNamespace

import pytest

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.ranker import Margins
from finance_context_agent.compound_rows import prepare_row_parts, resolve_row_parts

_ROWS = [
    {"label": label, "sheet": sheet, "row_key": f"{sheet}|{number}", "axis_ids": ["one"]}
    for sheet in ("Цех Альфа", "Цех Бета")
    for number, label in enumerate(("Страховые взносы", "Детали", "Тара"))
]
_QUESTION = (
    "Детали на листе «Цех Альфа» за 2026, а детали на листе «Цех Бета» за 2027, "
    "а тара на листе «Цех Альфа» за 2028"
)


class _Ranker:
    def __init__(self, selection="accept"):
        self.selection = selection
        self.calls = 0

    async def choose_many(self, question, menu):
        self.calls += 1
        assert question == _QUESTION
        assert len(menu) == 1
        prompt, options = menu["parts"]
        assert prompt and "none" in options
        assert all(sheet in options["parts"] for sheet in ("Цех Альфа", "Цех Бета"))
        if self.selection == "fail":
            raise ModelError("down", status=503)
        selected = "parts" if self.selection == "accept" else "none"
        return {"parts": SimpleNamespace(probabilities={selected: 0.99})}


@pytest.mark.asyncio
async def test_repeated_labels_keep_independent_row_keys_and_periods():
    parts = prepare_row_parts(_QUESTION, _ROWS)
    assert parts is not None
    outcome = await resolve_row_parts(_Ranker(), _QUESTION, parts, Margins(0.7, 0.1, 0.5, 5))
    assert outcome.status == "accepted"
    assert [(p.ident, p.row["row_key"], p.periods) for p in outcome.parts] == [
        ("row1", "Цех Альфа|1", ("2026",)),
        ("row2", "Цех Бета|1", ("2027",)),
        ("row3", "Цех Альфа|2", ("2028",)),
    ]


def test_a_formal_shared_prefix_applies_to_two_parts():
    parts = prepare_row_parts(
        "За 2027 на листе «Цех Бета»: страховые взносы и тара", _ROWS,
    )
    assert parts is not None
    assert [(p.row["row_key"], p.periods) for p in parts] == [
        ("Цех Бета|0", ("2027",)), ("Цех Бета|2", ("2027",)),
    ]


def test_scope_conflict_and_ordinary_single_row_are_not_resolved_by_guess():
    assert prepare_row_parts("Детали за 2027", _ROWS) is None
    assert prepare_row_parts("Детали и тара за 2027", _ROWS) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("selection", "status"), [("none", "ambiguous"), ("fail", "failed")])
async def test_clm_refusal_or_failure_cannot_create_an_execution_plan(selection, status):
    parts = prepare_row_parts(_QUESTION, _ROWS)
    assert parts is not None
    ranker = _Ranker(selection)
    outcome = await resolve_row_parts(ranker, _QUESTION, parts, Margins(0.7, 0.1, 0.5, 5))
    assert outcome.status == status
    assert not outcome.parts
    assert ranker.calls == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("part_missing", [False, True])
async def test_graph_reads_two_scoped_parts_without_cross_product(part_missing):
    from finance_context_agent.clients.ranker import Choice
    from finance_context_agent.settings import Settings
    from tests.fakes import FakeRanker, ScriptedModel
    from tests.test_graph import _graph, _turn
    from tests.test_operations import VALUES, _book, _obs, _row

    class Ranker(FakeRanker):
        async def choose_many(self, question, menu):
            if "parts" in menu:
                self.calls.append({"state": question, "questions": menu})
                return {"parts": Choice("parts", {"parts": 0.99})}
            return await super().choose_many(question, menu)

        async def choose(self, question, criteria, *args, **kwargs):
            if set(criteria) == set(VALUES):
                return Choice("values", VALUES)
            return await super().choose(question, criteria, *args, **kwargs)

    ranker = Ranker().push("books", {"books": 0.9, "other": 0.05})
    parser = _book(
        [
            _row("a", "Страховые взносы", sheet="Цех Альфа"),
            _row("b", "Страховые взносы", sheet="Цех Бета"),
            _row("c", "Тара", sheet="Цех Альфа"),
            _row("d", "Тара", sheet="Цех Бета"),
        ],
        {
            "a": _obs("a", [("2022", "11"), ("2023", "12")]),
            "b": _obs("b", [("2022", "21"), ("2023", "22")]),
            "c": _obs("c", [("2022", "31"), ("2023", "32")]),
            "d": _obs("d", [("2022", "41")] + ([] if part_missing else [("2023", "42")])),
        },
    )
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker, Settings(_env_file=None, row_parts_enabled=True)),
        "Страховые взносы на листе «Цех Альфа» за 2022, а тара на листе «Цех Бета» за 2023",
    )
    expected = {("a", "2022")} if part_missing else {("a", "2022"), ("d", "2023")}
    assert {(c["row_key"], c["period_id"]) for c in snap.values["citations"]} == expected
    assert snap.values["satisfactory"] is (not part_missing)
    assert {r["item"][0] for r in snap.values["plan_required"]} == {"row1", "row2"}
