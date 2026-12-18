"""Календарное окно и размерность изменения должны дожить до ответа."""

import json

import pytest

from finance_context_agent.clients.ranker import Choice
from finance_context_agent.settings import Settings
from tests.fakes import FakeParser, ScriptedModel, catalog_row
from tests.test_compare_periods import _ask, _fas, _row
from tests.test_graph import _graph, _turn
from tests.test_quarter_pair import cells
from tests.test_row_windows import WindowChoices


class ConfirmedPair(WindowChoices):
    async def choose_many(self, state, questions):
        if "window_subject" in questions:
            _, choices = questions["window_subject"]
            groups = json.loads(choices["pair"])["linked_sources"]
            assert len(groups) == 2 and {p["sheet"] for p in groups} == {"Доставка"}
            return {"window_subject": Choice("pair", {"pair": .99, "none": .01})}
        if "row" in questions:
            _, choices = questions["row"]
            key = next(k for k in choices if k.startswith("– "))
            return {"row": Choice(key, {key: .99})}
        if "verify" in questions:
            return {"verify": Choice("yes", {"yes": .99, "no": .01})}
        if "window_source" in questions:
            return {"window_source": Choice("none", {"none": .99})}
        return await super().choose_many(state, questions)


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize(("question", "expected"), [
    ("Сколько процентов к уплате только за второй квартал 2035? Нужна сумма в тыс. руб.", "N23"),
    ("На листе «Доставка» проценты к уплате за 2 квартал 2035?", "N23"),
    ("Проценты к уплате с начала 2035 до конца 2 квартала?", "N8"),
])
async def test_quarter_pair_preserves_correct_duration_with_display_markers(
    router, question, expected,
):
    parser = FakeParser()
    parser.axes = [{
        "id": "axis", "sheet": "Доставка", "grain": "quarter",
        "periods": [{"period_key": p} for p in ("2034Q4", *(f"2035Q{i}" for i in range(1, 5)))],
    }]
    parser.rows["job-1"] = [
        catalog_row("23", "Проценты к уплате", sheet="Доставка", axis=["axis"], kind="fact"),
        catalog_row("8", "– Проценты к уплате", sheet="Доставка", axis=["axis"], kind="fact"),
    ]
    parser.rows["job-1"][0]["has_formula"] = True
    q, c = cells()
    parser.observations["job-1", "23"] = q
    parser.observations["job-1", "8"] = c
    ranker = ConfirmedPair("confirmed")
    if router:
        ranker.push_route("row")
    answer = (await _turn(_graph(parser, ScriptedModel(), ranker,
                                 Settings(router_enabled=router)), question)).values
    assert answer["satisfactory"], answer["draft"]
    assert {x["cell"].split("!")[-1] for x in answer["citations"]} == {expected}


@pytest.mark.parametrize(("base", "other", "expected"), [
    (.16, .21, "+5.00 п.п."), (.21, .16, "-5.00 п.п."), (0., .18, "+18.00 п.п."),
    (-.04, .01, "+5.00 п.п."), (.21, .21, "0.00 п.п."),
])
async def test_metric_compare_points_uses_difference_not_relative(base, other, expected):
    fas = _fas([_row("2026", base), _row("2027", other)])
    fas.add_metric("dscr", "Покрытие", unit="ratio")
    snap = await _ask(fas, "DSCR за 2026 и 2027, на сколько процентных пунктов изменился?")
    assert expected in snap.values["draft"], snap.values["draft"]
    assert snap.values["satisfactory"], snap.values["gaps"]


@pytest.mark.parametrize("unit", [None, "money"])
async def test_points_rejected_when_scale_is_not_proved(unit):
    fas = _fas([_row("2026", 12), _row("2027", 14)])
    fas.add_metric("dscr", "Покрытие", unit=unit)
    snap = await _ask(fas, "DSCR за 2026 и 2027, изменение в п. п.?")
    assert not snap.values["satisfactory"]
    assert "compare_points_unit:dscr" in snap.values["gaps"]



@pytest.mark.parametrize(("question", "expected"), [
    ("на сколько процентных пунктов снизилась", ["change_points"]),
    ("изменение в п.п. и в процентах", ["change_points", "change_percent"]),
    ("на сколько процентов снизилась", ["change_percent"]),
    ("впервые ниже порога", ["first"]),
])
def test_points_unit_is_not_relative_growth(question, expected):
    from finance_context_agent.operations import detect_operations

    assert detect_operations(question) == expected


@pytest.mark.parametrize(("unit", "values", "wanted"), [
    ("ratio", ("0.31", "-0.07"), "-38.00 п.п."),
    ("percent", ("31", "-7"), "-38.00 п.п."),
    ("", ("31", "-7"), None),
])
def test_row_difference_does_not_infer_scale_from_magnitude(unit, values, wanted):
    from finance_context_agent.graph import _rounded_value
    from finance_context_agent.operations import OP_CHANGE_POINTS, operation_outcome

    out = operation_outcome(
        [OP_CHANGE_POINTS], ["Ставка"],
        {"Ставка": list(zip(("2034", "2035"), values, strict=True))},
        {}, _rounded_value, points_units={"Ставка": unit},
    )
    if wanted:
        assert wanted in out.text and not out.gaps
    else:
        assert out.gaps == ["operation_points_unit"]
        assert all("value" not in fact for fact in out.operation_facts)


async def test_relative_percent_remains_relative_and_points_keep_precision():
    fas = _fas([_row("2026", .161235), _row("2027", .218749)])
    fas.add_metric("dscr", "Покрытие", unit="ratio")
    snap = await _ask(fas, "DSCR за 2026 и 2027, изменение в п.п. и в процентах?")
    assert "+5.75 п.п. (+35.67%)" in snap.values["draft"]
    assert snap.values["satisfactory"]



async def test_relative_compare_does_not_change_without_points_unit():
    snap = await _ask(_fas(), "DSCR за 2026 и 2027, на сколько процентов изменился?")
    assert "+25.00%" in snap.values["draft"] and "п.п." not in snap.values["draft"]


async def test_two_books_keep_points_as_the_only_requested_difference():
    from tests.test_compare_books import _ask as compare_books
    from tests.test_compare_books import _fas as books_fas

    snap = await compare_books(
        books_fas(base={"2026": .4}, other={"2026": .42}),
        "Сравни DSCR с old.xlsx в процентных пунктах",
    )
    assert "| 2026 | 40.00% | 42.00% | +2.00 п.п. |" in snap.values["draft"]
    assert "+5.00%" not in snap.values["draft"]
    assert snap.values["satisfactory"]
