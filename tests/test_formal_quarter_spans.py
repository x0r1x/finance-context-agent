import pytest

from finance_context_agent.periods import (
    period_spans,
    periods_from_question,
    resolve_subyear_periods,
    rewrite_subyear_periods,
)


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("выручка в 1 квартале 2024", ["2024Q1"]),
        ("а в третьем квартале 2024?", ["2024Q3"]),
        ("а во втором квартале 2023?", ["2023Q2"]),
        ("результат в IV квартале 2025", ["2025Q4"]),
        ("за 1 и 3 кв 2025", ["2025Q1", "2025Q3"]),
        ("за третий квартал", []),
        ("за 2024", ["2024"]),
        ("за 2024-01", ["2024-01"]),
        ("за 5 квартал 2024", []),
        ("за 2 квартала 2024", ["2 квартала 2024"]),
    ],
)
def test_explicit_quarter_extraction_preserves_grain(question, expected):
    assert [value for value, _, _ in period_spans(question)] == expected


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("выручка за январь 2024", ["2024-01"]),
        ("результат в феврале 2025-го", ["2025-02"]),
        ("показатель к июню 2023", ["2023-06"]),
        ("выручка за сент. 2025", ["2025-09"]),
        ("сравни март и май 2020", ["2020-03", "2020-05"]),
        ("выручка из май 2024.xlsx", []),
    ],
)
def test_explicit_month_extraction_preserves_grain(question, expected):
    assert [value for value, _, _ in period_spans(question)] == expected


@pytest.mark.parametrize(
    ("question", "confirmed", "expected"),
    [
        ("а выручка в декабре?", ("2023Q1", "2023-02"), ("2023-12",)),
        ("а в III квартале?", ("2023-06",), ("2023Q3",)),
        ("а за Q4?", ("2023",), ("2023Q4",)),
        ("а за 1-й и 2-й кварталы?", ("2023",), ("2023Q1", "2023Q2")),
        ("в ноябре 2022?", ("2023",), ("2022-11",)),
        ("а за третий квартал?", ("2023", "2024Q3"), ()),
        ("а в апреле?", (), ()),
        ("а за последние два квартала?", ("2023",), None),
        ("а за 2 квартала?", ("2023",), ()),
        ("а в следующем квартале?", ("2023",), None),
        ("а в первом квартале после запуска?", ("2023",), ()),
        ("6 января 2024", ("2023",), ("2024-01-06",)),
        ("а в октябре из отчёта 2023.xlsx?", ("2024",), ("2024-10",)),
        ("покажи 2024", ("2023",), None),
        ("сравни февраль с апрелем 2021", ("2023",), ()),
        ("выручка из май.xlsx", ("2023",), None),
    ],
)
def test_bind_formal_subyear_only_to_confirmed_context(question, confirmed, expected):
    assert resolve_subyear_periods(question, confirmed) == expected


def test_rewrite_subyear_keeps_labels_and_coordinates():
    assert rewrite_subyear_periods("А выручка за январь и март?", ["2024Q3"]) == (
        "А выручка за 2024-01, 2024-03?"
    )
    assert rewrite_subyear_periods("А расходы во II квартале?", ["2024Q3"]) == (
        "А расходы во 2024Q2?"
    )
    assert rewrite_subyear_periods("А расходы за январь?", ["2023", "2024"]) == (
        "А расходы за январь?"
    )


def test_month_never_falls_back_to_year_when_axis_lacks_month():
    assert periods_from_question("выручка за январь 2024", []) == [{"period_key": "2024-01"}]
