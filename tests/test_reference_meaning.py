import pytest

from finance_context_agent.clients.ranker import Margins
from finance_context_agent.prior_context import reference_menu, resolve_reference


@pytest.mark.asyncio
async def test_menu_uses_confirmed_periods_and_never_rewrites_the_question():
    from types import SimpleNamespace

    class Ranker:
        async def choose_many(self, question, menu):
            assert question == "А расходы за этот же?"
            assert set(menu["period"][1]) == {
                "p0",
                "p1",
                "all",
                "relative_or_missing",
                "unmentioned",
                "outside_context",
            }
            return {
                "period": SimpleNamespace(probabilities={"p1": 0.99}),
                "operation": SimpleNamespace(probabilities={"none": 0.99}),
            }

    ctx = {"status": "confirmed", "periods": ["2027", "2028"]}
    selected = await resolve_reference(
        Ranker(), ctx, "А расходы за этот же?", Margins(0.75, 0.1, 0.5, 6)
    )
    assert selected.periods == ("2028",)
    assert selected.status == "resolved"
    assert "period" not in reference_menu(ctx, "А расходы за 2026?")


@pytest.mark.parametrize("outside", [False, True])
async def test_graph_semantic_ratio_uses_role_order_or_clarifies_new_subject(outside):
    from finance_context_agent.clients.ranker import Choice
    from finance_context_agent.settings import Settings
    from tests.fakes import FakeRanker, ScriptedModel
    from tests.test_graph import _graph, _turn
    from tests.test_operations import _book, _obs, _row

    parser = _book(
        [_row("p", "Отгрузки"), _row("f", "Возвраты")],
        {"p": _obs("p", [("2022", "48")], cells="C"), "f": _obs("f", [("2022", "64")], cells="E")},
    )
    ranker = FakeRanker()
    ordinary = ranker.choose_many
    operation_slots = []
    verifier_slots = []

    async def choose_many(question, menu):
        if set(menu) == {"follow"} and ("кратность" in question or "долг" in question):
            return {"follow": Choice("yes", {"yes": 0.99, "no": 0.01})}
        if "operation" in menu and "kind" not in menu:
            assert set(menu) == {"operation", "different_period", "outside_pair"}
            assert "48" in menu["outside_pair"][0] and "64" in menu["outside_pair"][0]
            assert "2022" in menu["different_period"][0]
            operation_slots.append(menu)
            return {
                "operation": Choice("ratio", {"ratio": 0.99}),
                "different_period": Choice("no", {"no": 0.99}),
                "outside_pair": (
                    Choice("yes", {"yes": 0.99}) if outside else Choice("no", {"no": 0.99})
                ),
            }
        if "role_1" in menu:
            assert not outside
            assert "1. «Отгрузки»" in question and "2. «Возвраты»" in question
            picks = {"role_1": "compared", "role_2": "base"}
            return {slot: Choice(key, {key: 0.99}) for slot, key in picks.items() if slot in menu}
        if set(menu) == {"0", "1", "2", "3"}:
            assert not outside
            assert "2022" in menu["0"][0]
            assert all(name in menu["2"][0] for name in ("Отгрузки", "Возвраты"))
            assert "знаменатель" in menu["3"][0]
            verifier_slots.append(menu)
            return {slot: Choice("yes", {"yes": 0.99}) for slot in menu}
        if "kind" in menu:
            # The normal router identifies the implied arithmetic in a new operand question.
            operation = "ratio" if "долг" in question.casefold() else "none"
            return {
                slot: Choice(key, {key: 0.99})
                for slot, key in {"kind": "row", "then": "none", "operation": operation}.items()
                if slot in menu
            }
        return await ordinary(question, menu)

    settings = Settings(_env_file=None, router_enabled=True, reference_semantic_menu_enabled=True)
    ranker.choose_many = choose_many
    graph = _graph(
        parser,
        ScriptedModel().push_text("Не получилось."),
        ranker,
        settings,
    )
    await _turn(graph, "Покажи Отгрузки за 2022")
    await _turn(graph, "Покажи Возвраты за 2022")
    question = "А долг к отгрузкам?" if outside else "А кратность первого ко второму?"
    snap = await _turn(graph, question)
    assert len(operation_slots) == 1
    assert len(verifier_slots) == int(not outside and settings.reference_crosscheck_enabled)
    if outside:
        assert "Не все данные есть" in snap.values["draft"]
        assert "в 0.75 раз" not in snap.values["draft"]
    else:
        assert "в 0.75 раз" in snap.values["draft"]


def test_unconfirmed_context_does_not_offer_periods_or_operands():
    ctx = {
        "status": "open",
        "periods": ["2030"],
        "observations": [{"normalized_value": "10"}, {"normalized_value": "20"}],
    }
    menu = reference_menu(ctx, "А сколько за тот же период?")
    assert set(menu["period"][1]) == {"relative_or_missing", "unmentioned", "outside_context"}
    assert "operands" not in menu

def test_reference_menus_separate_new_subject_and_period_from_uncertainty():
    ctx = {"status": "confirmed", "periods": ["2030"], "observations": [
        {"value": "10", "label": "Revenue", "period_id": "2030", "value_status": "cached"},
        {"value": "20", "label": "Expenses", "period_id": "2030", "value_status": "cached"},
        {"value": "30", "label": "Debt", "period_id": "2030", "value_status": "cached"},
    ]}
    menu = reference_menu(ctx, "What about debt to revenue?")
    assert "period" not in menu
    assert "different_period" in menu
    pairs = menu["operands"][1]
    assert set(pairs) == {"outside_context", "none", "v0_1", "v0_2", "v1_2"}
    assert pairs["v0_1"] == "Revenue / 2030 = 10; Expenses / 2030 = 20"

@pytest.mark.parametrize(("question", "expected"), [
    ("А выручка?", ("2030",)),
    ("А за январь?", ("2030-01",)),
    ("А за прошлый год?", ()),
    ("А за Q2?", ("2030Q2",)),
])
@pytest.mark.asyncio
async def test_single_candidate_does_not_call_combined_menu_when_disabled(question, expected):
    from types import SimpleNamespace

    class Ranker:
        async def choose_many(self, question, menu):
            assert set(menu) == {"different_period"}
            key = "no" if expected else "yes"
            return {"different_period": SimpleNamespace(probabilities={key: 0.99})}

    ctx = {"status": "confirmed", "periods": ["2030"]}
    result = await resolve_reference(
        Ranker(), ctx, question, Margins(0.75, 0.1, 0.5, 6), enabled=False
    )
    assert result.periods == expected


async def test_open_context_cannot_supply_year_to_formal_month():
    result = await resolve_reference(
        None, {"status": "open", "periods": ["2030"]}, "За январь?",
        Margins(0.75, 0.1, 0.5, 6), enabled=False,
    )
    assert result.status == "ambiguous"
    assert result.periods == ()


async def test_fixed_explicit_period_omits_period_slot_without_reusing_wrong_pair():
    from types import SimpleNamespace

    class Ranker:
        async def choose_many(self, question, menu):
            assert set(menu) == {"operation", "outside_pair"}
            return {
                "operation": SimpleNamespace(probabilities={"ratio": 0.99}),
                "outside_pair": SimpleNamespace(probabilities={"no": 0.99}),
            }

    ctx = {"status": "confirmed", "periods": ["2030"], "observations": [
        {"value": "10", "label": "Revenue", "period_id": "2030", "value_status": "cached"},
        {"value": "20", "label": "Expenses", "period_id": "2030", "value_status": "cached"},
    ]}
    result = await resolve_reference(
        Ranker(), ctx, "Каково их отношение за 2031?", Margins(0.75, 0.1, 0.5, 6),
    )
    assert result.status == "outside_context"
    assert result.periods == ("2031",)
    assert not result.operands


@pytest.mark.parametrize(("vote", "status"), [
    ({"no": 0.51, "yes": 0.49}, "ambiguous"),
    ({"yes": 0.99}, "outside_context"),
    (None, "failed"),
])
async def test_singleton_external_subject_or_failure_blocks_cache_even_when_menu_off(vote, status):
    from types import SimpleNamespace

    from finance_context_agent.clients.llm import ModelError

    ctx = {"status": "confirmed", "periods": ["2030"], "observations": [
        {"value": "10", "label": "Revenue", "period_id": "2030", "value_status": "cached"},
        {"value": "20", "label": "Expenses", "period_id": "2030", "value_status": "cached"},
    ]}

    class Ranker:
        async def choose_many(self, question, menu):
            assert set(menu) == {"different_period", "outside_pair"}
            if vote is None:
                raise ModelError("CLM unreachable")
            return {
                "different_period": SimpleNamespace(probabilities={"no": 0.99}),
                "outside_pair": SimpleNamespace(probabilities=vote),
            }

    selected = await resolve_reference(
        Ranker(), ctx, "Как чистый долг соотносится с выручкой?",
        Margins(0.75, 0.1, 0.5, 6), enabled=False,
    )
    assert selected.status == status
    assert not selected.operands


@pytest.mark.parametrize(
    ("question", "previous", "target", "ambiguous"),
    [
        ("За третий тоже, год не меняй.", ("2027Q1",), (), True),
        ("А за второй, год тот же?", ("2028Q4",), ("2028Q2",), False),
        ("За третий?", ("2028Q1", "2029Q1"), (), True),
    ],
)
def test_a_temporal_ordinal_does_not_inherit_the_wrong_quarter(
    question, previous, target, ambiguous,
):
    from finance_context_agent.prior_context import reference_period_targets

    explicit, _, _, invalid = reference_period_targets(
        question, (), previous, "", ("2027Q3", "2028Q2"), True
    )
    assert explicit == target
    assert invalid is ambiguous
