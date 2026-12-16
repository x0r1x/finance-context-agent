import pytest

from tests.test_calendar_period import _ask


@pytest.mark.parametrize("asked", [
    "Чистая прибыль за 2022 и 2040",
    "Чистая прибыль за 2022 и 2040-й",
])
async def test_missing_year_does_not_replace_available_value_or_complete_the_answer(asked):
    snap, parser, _ = await _ask(asked, "Years!r4", ["2022", "2023"])
    assert parser.observation_calls[-1]["period_ids"] == ["2022"]
    assert {citation["cell"] for citation in snap.values["citations"]} == {"A0"}
    assert "2040" in snap.values["draft"]
    assert snap.values["satisfactory"] is False
    assert "row_period_absent:2040" in snap.values["gaps"]


async def test_undirected_comparison_uses_calendar_order_not_text_order():
    snap, _, _ = await _ask(
        "Чистая прибыль за 2023 и 2022: посчитай разницу",
        "Years!r4", ["2022", "2023"],
    )
    assert "с 2022 по 2023" in snap.values["draft"]
    assert "+1.00" in snap.values["draft"]
    assert {(c["period_id"], c["cell"]) for c in snap.values["citations"]} == {
        ("2022", "A0"), ("2023", "A1"),
    }
    assert snap.values["satisfactory"] is True
