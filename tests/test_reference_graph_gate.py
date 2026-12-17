"""A related turn and a turn that needs a missing reference are not synonymous."""

import pytest
from langgraph.types import Command

from finance_context_agent.clients.ranker import Choice
from finance_context_agent.settings import Settings
from finance_context_agent.turn import run_config
from tests.fakes import FakeRanker, ScriptedModel
from tests.test_graph import _graph, _turn
from tests.test_operations import _book, _obs, _row


@pytest.mark.parametrize(("follow", "expected"), [
    ("Покажс оборот за 2029", "74"),
    ("Не за 2028. Без периода.", ""),
    ("Оборот не надо за тот год", ""),
    ("Покажи годовой Оборот", "41"),
    ("Покажи Оборот не за 2028, а за 2029", "74"),
    ("Оборот покажи за прежний год", "41"),
])
async def test_numeric_reference_gate_on_real_graph(follow, expected):
    parser = _book(
        [_row("sales", "Оборот")],
        {"sales": _obs("sales", [("2028", "41"), ("2029", "74")], cells="CD")},
    )
    parser.axes[0]["periods"] = [{"period_key": year} for year in ("2028", "2029")]
    ranker = FakeRanker()
    ordinary = ranker.choose_many
    references = []

    async def choose_many(question, menu):
        if set(menu) == {"follow"}:
            return {"follow": Choice("yes", {"yes": 0.99})}
        if set(menu) == {"different_period"}:
            references.append("period")
            assert "2028" in menu["different_period"][0]
            return {"different_period": Choice("no", {"no": 0.99})}
        if set(menu) == {"0"}:
            references.append("verify")
            assert "2028" in menu["0"][0]
            return {"0": Choice("yes", {"yes": 0.99})}
        if "kind" in menu:
            result = {"kind": "row", "then": "none", "operation": "none"}
            return {slot: Choice(result[slot], {result[slot]: 0.99})
                    for slot in menu if slot in result}
        assert not ({"period", "outside_pair", "operands"} & set(menu))
        return await ordinary(question, menu)

    ranker.choose_many = choose_many
    graph = _graph(
        parser, ScriptedModel(), ranker,
        Settings(_env_file=None, router_enabled=True, reference_semantic_menu_enabled=True,
                 reference_crosscheck_enabled=True),
    )
    first = await _turn(graph, "Покажи оборот за 2028")
    assert "41" in first.values["draft"]
    assert references == []
    snap = await _turn(graph, follow)
    if expected:
        assert expected in snap.values["draft"]
        assert snap.values["satisfactory"]
        assert references == (["period", "verify"] if "прежний" in follow else [])
        if expected == "74":
            assert "41" not in snap.values["draft"]
    else:
        assert "41" not in snap.values["draft"] and "74" not in snap.values["draft"]
        assert "part_slot_ambiguous:prior_context" in snap.values["gaps"]
        assert references == []




@pytest.mark.parametrize("mode", ["both", "veto", "explicit"])
async def test_two_row_period_references_do_not_share_a_veto(mode):
    decline_second = mode != "both"
    parser = _book(
        [_row("sales", "Оборот"), _row("costs", "Расходы")],
        {
            "sales": _obs("sales", [("2028", "41"), ("2029", "74")], cells="CD"),
            "costs": _obs("costs", [("2028", "17"), ("2029", "99")], cells="FG"),
        },
    )
    parser.axes[0]["periods"] = [{"period_key": year} for year in ("2028", "2029")]
    ranker = FakeRanker()
    ordinary = ranker.choose_many
    checks = []

    async def choose_many(question, menu):
        if set(menu) == {"follow"}:
            return {"follow": Choice("yes", {"yes": 0.99})}
        if set(menu) == {"different_period"}:
            return {"different_period": Choice("no", {"no": 0.99})}
        if set(menu) == {"0"}:
            first = "Оборот" in question.splitlines()[0]
            key = "no" if decline_second and not first else "yes"
            checks.append((first, key))
            return {"0": Choice(key, {key: 0.99})}
        if "kind" in menu:
            values = {"kind": "row", "then": "none", "operation": "none"}
            return {slot: Choice(values[slot], {values[slot]: 0.99})
                    for slot in menu if slot in values}
        return await ordinary(question, menu)

    ranker.choose_many = choose_many
    graph = _graph(
        parser, ScriptedModel(), ranker,
        Settings(_env_file=None, router_enabled=True, reference_semantic_menu_enabled=True,
                 reference_crosscheck_enabled=True),
    )
    await _turn(graph, "Оборот покажи за 2028")
    request = (
        "Оборот за 2029; Расходы не за 2028" if mode == "explicit"
        else "Оборот за прежний год; Расходы за тот же период"
    )
    snap = await _turn(graph, request)
    assert checks == ([] if mode == "explicit"
                      else [(True, "yes"), (False, "no" if decline_second else "yes")])
    assert ("74" if mode == "explicit" else "41") in snap.values["draft"]
    expected_cells = {
        "explicit": {"D5"}, "veto": {"C5"}, "both": {"C5", "F5"},
    }
    assert {item["cell"] for item in snap.values["citations"]} == expected_cells[mode]
    if decline_second:
        assert "17" not in snap.values["draft"] and "99" not in snap.values["draft"]
        assert "part_slot_ambiguous:Расходы" in snap.values["gaps"]
        assert not snap.values["satisfactory"]
    else:
        assert "17" in snap.values["draft"] and "99" not in snap.values["draft"]


async def test_user_route_pick_keeps_verified_period_without_new_reference_call():
    parser = _book(
        [_row("sales", "Оборот")],
        {"sales": _obs("sales", [("2028", "41"), ("2029", "74")], cells="CD")},
    )
    parser.axes[0]["periods"] = [{"period_key": year} for year in ("2028", "2029")]
    ranker = FakeRanker()
    ordinary = ranker.choose_many
    references = []

    async def choose_many(question, menu):
        if set(menu) == {"follow"}:
            return {"follow": Choice("yes", {"yes": 0.99})}
        if set(menu) == {"different_period"}:
            references.append("scope")
            return {"different_period": Choice("no", {"no": 0.99})}
        if set(menu) == {"0"}:
            references.append("verify")
            return {"0": Choice("yes", {"yes": 0.99})}
        if "kind" in menu:
            kind = (Choice("row", {"row": 0.44, "other": 0.43}) if "прежний" in question
                    else Choice("row", {"row": 0.99}))
            simple = {"kind": kind, "then": Choice("none", {"none": 0.99}),
                      "operation": Choice("none", {"none": 0.99})}
            return {slot: simple[slot] for slot in menu if slot in simple}
        return await ordinary(question, menu)

    ranker.choose_many = choose_many
    graph = _graph(
        parser, ScriptedModel(), ranker,
        Settings(_env_file=None, router_enabled=True, reference_semantic_menu_enabled=True,
                 reference_crosscheck_enabled=True),
    )
    await _turn(graph, "Покажи Оборот за 2028")
    paused = await _turn(graph, "Оборот покажи за прежний год")
    assert paused.next == ("ask_user",)
    ask = paused.values["ask"]
    assert ask["reference_periods"] == ["2028"]
    choice = next(item["n"] for item in ask["options"] if item.get("kind") == "row")
    assert references == ["scope", "verify"]
    config = run_config("thread-1")
    await graph.ainvoke(Command(resume=str(choice)), config, durability="sync")
    snap = await graph.aget_state(config)
    assert references == ["scope", "verify"]
    assert "41" in snap.values["draft"] and "74" not in snap.values["draft"]
    assert {cell["cell"] for cell in snap.values["citations"]} == {"C5"}


async def test_full_new_arithmetic_ignores_previously_confirmed_operands():
    books = [("sales", "Оборот", "2028", "410", "B"), ("costs", "Расходы", "2028", "270", "D"),
             ("stock", "Запасы", "2029", "20", "F"), ("assets", "Активы", "2029", "100", "H")]
    parser = _book(
        [_row(key, label) for key, label, *_ in books],
        {key: _obs(key, [(period, value)], cells=cell)
         for key, _, period, value, cell in books},
    )
    parser.axes[0]["periods"] = [{"period_key": year} for year in ("2028", "2029")]
    ranker = FakeRanker()
    ordinary = ranker.choose_many

    async def choose_many(question, menu):
        if set(menu) == {"follow"}:
            return {"follow": Choice("yes", {"yes": 0.99})}
        if "kind" in menu:
            values = {"kind": "row", "then": "none", "operation": "none"}
            return {slot: Choice(values[slot], {values[slot]: 0.99})
                    for slot in menu if slot in values}
        if "role_1" in menu:
            roles = {}
            for i, line in enumerate(question.split("Строки:\n")[-1].splitlines(), start=1):
                key = "compared" if "Запасы" in line else "base"
                roles[f"role_{i}"] = Choice(key, {key: 0.99})
            return roles
        assert not ({"different_period", "outside_pair", "operands", "0"} & set(menu))
        assert not ("operation" in menu and "kind" not in menu)
        return await ordinary(question, menu)

    ranker.choose_many = choose_many
    graph = _graph(
        parser, ScriptedModel(), ranker,
        Settings(_env_file=None, router_enabled=True, reference_semantic_menu_enabled=True,
                 reference_crosscheck_enabled=True),
    )
    await _turn(graph, "Оборот покажи за 2028")
    await _turn(graph, "Расходы покажи за 2028")
    snap = await _turn(graph, "Какая доля Запасы в Активы за 2029?")
    assert "20.00%" in snap.values["draft"]
    assert "410" not in snap.values["draft"] and "270" not in snap.values["draft"]
    assert snap.values["satisfactory"]


async def test_a_part_without_time_is_named_and_the_affordable_one_is_answered():
    """Времени хватает на одно чтение: первая часть с числом, вторая названа."""
    parser = _book(
        [_row("sales", "Оборот"), _row("costs", "Расходы")],
        {
            "sales": _obs("sales", [("2028", "41"), ("2029", "74")], cells="CD"),
            "costs": _obs("costs", [("2028", "17"), ("2029", "99")], cells="FG"),
        },
    )
    parser.axes[0]["periods"] = [{"period_key": year} for year in ("2028", "2029")]
    ranker = FakeRanker()
    ordinary = ranker.choose_many

    async def choose_many(question, menu):
        if set(menu) == {"follow"}:
            return {"follow": Choice("yes", {"yes": 0.99})}
        if "kind" in menu:
            values = {"kind": "row", "then": "none", "operation": "none"}
            return {slot: Choice(values[slot], {values[slot]: 0.99})
                    for slot in menu if slot in values}
        return await ordinary(question, menu)

    ranker.choose_many = choose_many
    common = {"router_enabled": True, "reference_semantic_menu_enabled": True,
              "reference_crosscheck_enabled": True, "ranker_timeout_sec": 60}
    probe = Settings(_env_file=None, lock_ttl_sec=3000, **common)
    lock = int(probe.compare_books_worst(0) + 1.5 * probe.reference_part_timeout())
    graph = _graph(parser, ScriptedModel(), ranker,
                   Settings(_env_file=None, lock_ttl_sec=lock, **common))
    await _turn(graph, "Оборот покажи за 2028")
    values = (await _turn(graph, "Оборот за 2029; Расходы за тот же период")).values
    assert "74" in values["draft"] and "99" not in values["draft"], values["draft"]
    assert {item["cell"] for item in values["citations"]} == {"D5"}
    assert "part_time_budget:Расходы" in values["gaps"] and not values["satisfactory"]
