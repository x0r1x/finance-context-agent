"""Длительность проверяется по ссылкам и сбросу, не по похожим значениям."""
import pytest

from finance_context_agent.row_windows import prove_quarter_pair


def cells():
    periods = ("2034Q4", "2035Q1", "2035Q2", "2035Q3", "2035Q4")
    def series(row, values):
        return [
            {
                "period_id": period, "row_key":str(row),
                "source": {"sheet":"Доставка", "cell": f"{col}{row}"},
                "timeline":{"axis_id":"axis"}, "value":value,
                "value_status": "zero_explicit" if value=="0" else "cached",
                "unit":{"kind":"money","currency":"RUB","scale":"k"}, "scale_factor":1000,
                "formula":{"text": (
                    '=IF(R9C="1",R[-15]C,R[-15]C-R[-15]C[-1])' if row==23 else None
                )},
            }
            for period,col,value in zip(periods,"LMNOP",values,strict=True)
        ]
    return series(23,["57","20","0","18","26"]), series(8,["100","20","20","38","64"])


def test_same_sheet_pair_uses_period_and_refs_even_if_points_are_shuffled():
    discrete, accumulated = cells()
    assert prove_quarter_pair("2035", discrete[::-1], accumulated[2:]+accumulated[:2])


@pytest.mark.parametrize("mode", [
    "difference", "cached_conflict", "number_same_wrong_row", "control_shift",
    "foreign_sheet", "missing", "no_reset_evidence", "blank", "different_basis",
])
def test_numerical_coincidence_is_not_proof(mode):
    discrete, accumulated = cells()
    if mode == "difference":
        discrete[2]["formula"]["text"] = "=R[-15]C-R[-15]C[-1]"
    if mode == "cached_conflict":
        discrete[2]["value"] = "1"
    if mode == "number_same_wrong_row":
        accumulated[2]["source"]["cell"] = "N12"
    if mode == "control_shift":
        discrete[2]["formula"]["text"] = '=IF(R10C="1",R[-15]C,R[-15]C-R[-15]C[-1])'
    if mode == "foreign_sheet":
        accumulated[3]["source"]["sheet"] = "Other"
    if mode == "missing":
        accumulated.pop()
    if mode == "no_reset_evidence":
        accumulated[0]["value"] = "0"
    if mode == "blank":
        discrete[2].update(value=None,value_status="empty")
    if mode == "different_basis":
        accumulated[2]["unit"]["currency"] = "EUR"
    assert not prove_quarter_pair("2035", discrete, accumulated)
