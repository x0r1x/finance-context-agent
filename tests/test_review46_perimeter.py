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
    # Числа есть только в пунктах меню, у каждого места свои: ответом ни одно не стало.
    assert not state["draft"] and not state["evidence"]


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
async def test_quarters_of_one_report_do_not_answer_for_the_other(router, reverse):
    """Кварталы 2023 есть только в консолидированной строке, спрошена отдельная."""
    parser, _, graph = _setup("agree", router, reverse)
    for row in parser.rows["job-1"]:
        row["label_path"] = [
            "Консолидированная отчётность" if row["row_key"] == "b" else "Отдельная отчётность"
        ]
    for axis in parser.axes:
        year = "2021" if axis["sheet"] == "Ledger" else "2023"
        axis["grain"] = "quarter"
        axis["periods"] = [{"period_key": f"{year}Q{n}"} for n in range(1, 5)]
    state = (await _turn(
        graph, "Чему равна операционная прибыль в отдельной отчётности поквартально за 2023 год?",
    )).values
    assert (state.get("ask") or {}).get("kind") == "row_place", state["draft"]
    assert not state["satisfactory"] and not state["citations"]
    # Числа есть только в пунктах меню, у каждого места свои: ответом ни одно не стало.
    assert not state["draft"] and not state["evidence"]
