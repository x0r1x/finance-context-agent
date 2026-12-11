from __future__ import annotations

import pytest

from finance_context_agent.anchors import AnchorChoice
from finance_context_agent.period_ask import period_question, period_scope
from tests.fakes import FakeParser, ScriptedModel, catalog_row, observation
from tests.test_graph import _graph, _ranker, _turn

QUESTION = "В первом и втором кварталах 2024 штрафы поставщикам были нулевые или данных нет?"
VALUES = {"values": 0.95, "structure": 0.03, "reading": 0.02}
AXES = [{
    "id": "Facts!r4",
    "grain": "quarter",
    "periods": [{"period_key": f"2024Q{n}"} for n in range(1, 5)],
}, {
    "id": "Years!r4",
    "grain": "year",
    "periods": [{"period_key": "2024"}],
}]


async def _no_clm(*_args):
    return AnchorChoice(status="failed")


def _book(observations):
    parser = FakeParser()
    parser.axes = AXES
    parser.rows["job-1"] = [
        catalog_row("fee", "Штрафы поставщикам", sheet="Facts", axis=["Facts!r4"])
    ]
    parser.observations[("job-1", "fee")] = observations
    return parser


def _obs(key, value, status):
    return observation("fee", key, value, {"2024Q1": "J18", "2024Q2": "K18"}[key], status=status)


async def test_quarter_list_answers_blank_and_zero_for_requested_periods():
    parser = _book([_obs("2024Q1", "", "empty"), _obs("2024Q2", "0", "zero_explicit")])
    ranker = _ranker(("values", VALUES))
    result = await _turn(_graph(parser, ScriptedModel(), ranker), QUESTION)
    text = result.values["draft"]
    assert "| 2024Q2 | 0 |" in text
    assert "Facts / Штрафы поставщикам, 2024Q1: нет данных." in text
    assert "2024Q3" not in text and "2024Q4" not in text
    assert parser.observation_calls[-1]["period_ids"] == ["2024Q1", "2024Q2"]
    assert not result.values["gaps"]
    assert result.values["satisfactory"] is True


async def test_omitted_quarter_is_not_claimed_to_be_empty_or_zero():
    parser = _book([_obs("2024Q2", "0", "zero_explicit")])
    result = await _turn(_graph(parser, ScriptedModel(), _ranker(("values", VALUES))), QUESTION)
    assert "2024Q1: парсер не вернул значение." in result.values["draft"]
    assert "| 2024Q2 | 0 |" in result.values["draft"]
    assert "row_observation_missing:2024Q1" in result.values["gaps"]


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        (QUESTION, "2024Q1, 2024Q2"),
        ("За 1-й, 2-й и 4-й кварталы 2024 года", "2024Q1, 2024Q2, 2024Q4"),
        ("В I и III кварталах 2024", "2024Q1, 2024Q3"),
        ("За первый и третий кварталы 2024", "2024Q1, 2024Q3"),
        ("В четвёртом и втором кварталах 2024", "2024Q4, 2024Q2"),
    ],
)
def test_shared_year_binds_to_discrete_quarters(question, expected):
    assert expected in period_question(question)


def test_quarter_list_does_not_replace_business_anchors_or_ranges():
    for text in (
        "В первом и втором кварталах эксплуатации",
        "В первом–третьем кварталах 2024",
    ):
        assert period_question(text) == text.casefold()


async def test_quarters_unavailable_on_selected_axis_do_not_fall_back_to_year():
    parser = _book([])
    scope = await period_scope(
        QUESTION, parser=parser, job_id="job-1", chooser=_no_clm, axis_ids=["Years!r4"]
    )
    assert scope.keys == []
    assert scope.gaps == ["period_quarter_absent:2024Q1", "period_quarter_absent:2024Q2"]
