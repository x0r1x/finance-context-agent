import json

import pytest
from httpx import ASGITransport, AsyncClient, MockTransport, Response

from finance_context_agent.app import create_app
from finance_context_agent.clients.lock import MemoryThreadLock
from finance_context_agent.clients.parser import ParserClient
from finance_context_agent.clients.ranker import Choice, ModelError
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.settings import Settings
from tests.fakes import FakeRanker, ScriptedModel, catalog_row, observation
from tests.test_api import _payload
from tests.test_calendar_period import VALUES, _book
from tests.test_graph import _graph, _turn

BOOKS = {"books": 0.96, "other": 0.01}
LABEL = "Operating income"
QUERY = "Операционная прибыль в 2023 к 2022, посчитай разницу"


class ChooseSources(FakeRanker):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.source_calls = []

    async def choose(self, state, criteria, **kw):
        if "values" in criteria:
            return Choice("values", VALUES)
        return await super().choose(state, criteria, **kw)

    async def choose_many(self, state, questions):
        if questions and all(k.startswith("source_") for k in questions):
            self.source_calls.append(questions)
            if self.mode == "unavailable":
                raise ModelError("offline")
            return {
                name: Choice(key, {key: 0.97})
                for name, (_, opts) in questions.items()
                for key in ["unresolved" if self.mode == "semantic" and name == "source_1"
                            else "applicable"]
                if key in opts
            }
        return await super().choose_many(state, questions)


def _annual_sources(mode, reverse=False):
    parser = _book("Ledger!r4", ["2022", "2023"])
    parser.rows["job-1"] = []
    parser.axes = []
    names = [("a", "Ledger"), ("b", "Summary")]
    if mode in {"third", "all_three", "four"}:
        names.append(("c", "Reports"))
    if mode == "four":
        names.append(("d", "Archive"))
    for key, sheet in reversed(names) if reverse else names:
        axis = f"{sheet}!r4"
        registry = catalog_row(
            key, LABEL, sheet=sheet, axis=[axis], label_path=[LABEL], kind="fact",
        )
        parser.rows["job-1"].append(registry)
        period_keys = ["2022", "2023"]
        parser.axes.append({
            "id": axis, "sheet": sheet, "grain": "year",
            "periods": [{"period_key": period} for period in period_keys],
        })
        values = ["73.25", "91.25"]
        if mode == "zero":
            values[0] = "0"
        if key == "b" and mode == "round":
            values[1] = "91.251"
        if key == "b" and mode == "offset":
            values = ["70.25", "88.25"]
        if key == "c" and mode == "third":
            values[1] = "94.25"
        if mode == "precision":
            values[0] = "1.00000000000000000000000000001" if key == "a" else "1"
        cols = {"a": "J", "b": "M", "c": "Q", "d": "R"}
        rows = [
            observation(key, period, value, f"{cols[key]}{i+5}", label=LABEL)
            for i, (period, value) in enumerate(zip(period_keys, values, strict=True))
        ]
        for item in rows:
            item["source"]["sheet"] = sheet
            item["unit"].update(kind="money", currency="RUB")
            item["formula"]["text"] = f"={cols[key]}3+{cols[key]}4"
        if key == "b":
            if mode == "blank":
                rows[1].update(value="", normalized_value="", value_status="empty")
            if mode == "currency":
                rows[1]["unit"]["currency"] = "EUR"
            if mode == "scale":
                rows[1]["unit"]["scale"] = "m"
            if mode == "missing_unit":
                rows[1]["unit"] = {"scale": "unit"}
            if mode == "axis":
                parser.axes[-1]["periods"][1]["flags"] = {"forecast": True}
            if mode == "missing":
                rows.pop()
            if mode == "duplicate":
                rows[1] = rows[0]
            if mode == "source":
                rows[1]["source"]["sheet"] = "Elsewhere"
        parser.observations[("job-1", key)] = rows
    return parser


def _setup(mode, router, reverse=False, *, literal=False):
    parser = _annual_sources(mode, reverse=reverse)
    ranker = ChooseSources(mode).push("books", BOOKS)
    if router:
        ranker.push_route("row")
    if not literal:
        ranker.push_answers({"verify": ("yes", {"yes": 0.97, "no": 0.02})})
    return parser, ranker, _graph(
        parser, ScriptedModel(), ranker, Settings(router_enabled=router),
    )


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize(("mode", "reverse", "expected"), [
    ("agree", False, "+18.00"), ("agree", True, "+18.00"), ("zero", True, "+91.25"),
])
async def test_agreement_computes_once_and_cites_each_place(router, mode, reverse, expected):
    parser, ranker, graph = _setup(mode, router, reverse)
    snap = await _turn(graph, QUERY)
    draft = snap.values["draft"]
    assert snap.values["satisfactory"] is True
    assert draft.count(expected) == 1
    assert draft.count("| 2022 |") == draft.count("| 2023 |") == 1
    assert {c["cell"].split("!")[-1] for c in snap.values["citations"]} == {
        "J5", "J6", "M5", "M6",
    }
    assert len(parser.observation_calls) == 2  # Один срез на каждое место.
    assert len(ranker.source_calls) == 1 and len(ranker.source_calls[0]) == 2
    assert "Ledger!J5" in draft and "Summary!M5" in draft
    assert not any(step.get("resolved_scope") for step in snap.values["steps"])


@pytest.mark.parametrize("mode", [
    "third", "round", "offset", "blank", "axis", "currency",
    "semantic", "unavailable", "missing", "duplicate", "source", "four",
    "precision", "scale", "missing_unit",
])
async def test_proof_keeps_ambiguity_without_publishing_a_number(mode):
    _, _, graph = _setup(mode, False)
    snap = await _turn(graph, QUERY)
    assert snap.values["ask"]["kind"] == "row_place"
    assert not snap.values["satisfactory"]
    assert not snap.values["citations"]
    assert "row_places" in snap.values["gaps"]


@pytest.mark.parametrize("question", [
    "Какая формула Operating income за 2023?",
    "Сравни Operating income на листах Ledger и Summary за 2023",
])
async def test_non_numeric_or_named_places_are_not_collapsed(question):
    _, ranker, graph = _setup("agree", False, literal=True)
    await _turn(graph, question)
    assert not ranker.source_calls



@pytest.mark.parametrize("router", [False, True])
async def test_three_places_agree_without_any_authoritative_sheet(router):
    parser, ranker, graph = _setup("all_three", router)
    snap = await _turn(graph, QUERY)
    draft = snap.values["draft"]
    assert snap.values["satisfactory"] is True
    assert draft.count("+18.00") == 1
    assert {item["row_key"] for item in snap.values["citations"]} == {"a", "b", "c"}
    assert len(parser.observation_calls) == len(ranker.source_calls[0]) == 3


@pytest.mark.parametrize("router", [False, True])
async def test_translated_label_uses_the_same_annual_agreement(router):
    parser = _annual_sources("agree")
    ranker = ChooseSources("agree").push("books", BOOKS)
    if router:
        ranker.push_route("row")
    model = ScriptedModel().push_text("Operating income in 2023")
    snap = await _turn(
        _graph(parser, model, ranker, Settings(router_enabled=router)),
        "Чему равна операционная прибыль за 2023?",
    )
    assert model.seen
    assert snap.values["satisfactory"] is True
    assert {c["cell"].split("!")[-1] for c in snap.values["citations"]} == {"J6", "M6"}


async def test_independent_question_after_a_shared_series_does_not_inherit_the_book_location():
    parser, ranker, graph = _setup("agree", False)
    first = await _turn(graph, QUERY)
    assert first.values["satisfactory"]
    parser.rows["job-1"].append(catalog_row(
        "new", "Валовая маржа", sheet="Reports", axis=["Ledger!r4"], kind="fact",
    ))
    parser.observations[("job-1", "new")] = [
        observation("new", "2022", "27", "C12", label="Валовая маржа"),
    ]
    ranker.push("books", BOOKS)
    second = await _turn(graph, "Какая валовая маржа за 2022?")
    assert second.values["satisfactory"]
    assert {c["cell"] for c in second.values["citations"]} == {"C12"}
    assert len(ranker.source_calls) == 1


class ShowsSourceTerms(ChooseSources):
    async def choose_many(self, state, questions):
        if questions and all(k.startswith("source_") for k in questions):
            assert "Основной результат" in state
            assert "Компенсация" in state
            assert "91.25" not in state
        return await super().choose_many(state, questions)


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
async def test_agreement_sees_same_sheet_formula_roles_without_cell_values(router, reverse):
    parser = _annual_sources("ok", reverse)
    for row in list(parser.rows["job-1"]):
        sheet, axis = row["sheet"], row["axis_ids"][0]
        for point in parser.observations[("job-1", row["row_key"])]:
            point["timeline"] = {"axis_id": axis}
        for n, label in ((3, "Основной результат"), (4, "Компенсация")):
            parser.rows["job-1"].append(catalog_row(
                f"{sheet}|{n}|{axis}", label, sheet=sheet, axis=[axis], kind="fact",
            ))
    ranker = ShowsSourceTerms("ok").push("books", BOOKS)
    if router:
        ranker.push_route("row")
    graph = _graph(parser, ScriptedModel(), ranker, Settings(router_enabled=router))
    selected = await _turn(graph, "Operating income за 2022 и 2023?")
    assert selected.values["satisfactory"]
    assert ranker.source_calls


@pytest.mark.parametrize("router", [False, True])
async def test_unresolved_sources_show_two_real_places_in_chat_api(router):
    parser, ranker, graph = _setup("semantic", router, literal=True)
    app = create_app(
        Settings(_env_file=None, auth_disabled=True, router_enabled=router),
        graph=graph, lock=MemoryThreadLock(),
        registry=MemoryBookRegistry({owner_key("local", "local"): ["job-1"]}),
        parser=parser, redis=None,
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await client.post("/v1/chat/completions", json=_payload(
            "Operating income за 2022 и 2023?", job_id="job-1",
        ))
    assert response.status_code == 200
    answer = response.json()["choices"][0]["message"]["content"]
    ledger, summary = (line for line in answer.splitlines() if line[:3] in ("1. ", "2. "))
    assert ledger.startswith("1. лист Ledger: ячейка ") and "2023 = " in ledger
    assert summary.startswith("2. лист Summary: ячейка ") and "2023 = " in summary
    assert len(ranker.source_calls) == 1

class CatalogAgreement(ChooseSources):
    async def choose_many(self, state, questions):
        if set(questions) == {"verify"}:
            return {"verify": Choice("yes", {"yes": .97, "no": .02})}
        if {"kind", "then", "operation"} <= questions.keys():
            keys = {"kind": "row", "then": "none", "operation": "none"}
            assert all(key in questions[name][1] for name, key in keys.items())
            return {name: Choice(key, {key: .97}) for name, key in keys.items()}
        if questions and all(k.startswith("source_") for k in questions):
            head, raw = state.rsplit("\nМеста: ", 1)
            places = json.loads(raw)
            assert "Значения, единицы и периоды сверены по каждой запрошенной точке" in head
            assert all(p["parser_hints"]["currency"] == "RUB" for p in places)
            assert all(p["has_formula"] is True for p in places)
            assert all("91.25" not in str(p) and "73.25" not in str(p) for p in places)
        return await super().choose_many(state, questions)


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize(("mode", "query", "number"), [
    ("agree", QUERY, "+18.00"),
    ("agree", "На сколько процентов Operating income вырос за 2023 к 2022?", "+24.57"),
    ("semantic", QUERY, ""),
    ("round", QUERY, ""),
])
async def test_agreement_keeps_grounded_comparison_context_across_fcb_wire(
    router, mode, query, number,
):
    parser = _annual_sources(mode)
    rows = [
        {**row, "has_formula": True, "hints": {"unit": "money", "currency": "RUB", "scale": "unit"}}
        for row in parser.rows["job-1"]
    ]
    async with AsyncClient(transport=MockTransport(
        lambda _: Response(200, json={"schema_version": "catalog-2", "total": 2, "rows": rows}),
    )) as http:
        parser.rows["job-1"] = await ParserClient("http://mock.fcb", client=http).list_rows("job-1")
    ranker = CatalogAgreement(mode).push("books", BOOKS)
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker, Settings(router_enabled=router)), query,
    )
    if number:
        assert snap.values["satisfactory"]
        assert number in snap.values["draft"]
        assert {x["cell"].split("!")[-1] for x in snap.values["citations"]} == {
            "J5", "J6", "M5", "M6",
        }
    else:
        assert not snap.values["satisfactory"] and not snap.values["citations"]
        assert snap.values["ask"]["kind"] == "row_place"
    assert len(ranker.source_calls) == (0 if mode == "round" else 1)


@pytest.mark.parametrize("question", [
    "Операционная прибыль с 2022 к 2023, посчитай разницу",
    "Операционная прибыль в 2023 к 2022, посчитай разницу",
])
@pytest.mark.parametrize("mode", ["semantic", "unavailable", "source"])
async def test_any_proven_comparison_side_keeps_the_place_menu(question, mode):
    _, _, graph = _setup(mode, False)
    snap = await _turn(graph, question)
    assert snap.values["ask"]["kind"] == "row_place", snap.values["draft"]
    assert not snap.values["citations"]
