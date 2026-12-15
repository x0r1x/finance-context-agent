"""Покрытие оси не доказывает периметр отчётности."""

import pytest

from tests.test_agreeing_row_sources import _setup
from tests.test_graph import _turn


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("sections", "subject"), [
    (("Отдельная отчётность", "Консолидированная отчётность"), "в отдельной отчётности"),
    (("Завод Восток", "Группа предприятий"), "по отдельному предприятию"),
    (("", ""), ""),
])
async def test_unique_year_axis_is_not_evidence_of_reporting_perimeter(
    router, reverse, sections, subject,
):
    parser, _, graph = _setup("agree", router, reverse)
    for row in parser.rows["job-1"]:
        row["label_path"] = [sections[row["row_key"] == "b"]]
    next(axis for axis in parser.axes if axis["sheet"] == "Ledger")["periods"] = [
        {"period_key": "2021"},
    ]
    state = (await _turn(graph, f"Чему равна операционная прибыль {subject} за 2023?")).values
    assert (state.get("ask") or {}).get("kind") == "row_place"
    assert not state["satisfactory"] and not state["citations"]
    assert parser.observation_calls == []
