"""Слова «факт» и «прогноз» - только по пометке книги; сигнал не пропадает без неё."""

import datetime
import re

import pytest

from finance_context_agent.finance import audit
from finance_context_agent.finance import controls as c

# Слова, на которые нужна явная пометка книги. «фактом не помечен» - можно.
MARKED_ONLY = re.compile(
    r"последний факт |в факте|на горизонте прогноза|истори|фактическ|\bпрогноз"
)

ROWS = [
    ("Выручка", [1000, 500, 510, 520]),
    ("Чистая прибыль", [50, -20, 60, 70]),
    ("DSCR", [1.5, 0.8, 1.6, 1.7]),
    ("Остаток денежных средств на конец периода", [100, -30, 90, 95]),
]


class Parser:
    def __init__(self, periods, rows=ROWS):
        self.periods, self.rows = periods, rows

    async def head_catalog_etag(self, job):
        return str(id(self))

    async def get_context(self, job):
        rows = [
            dict(
                row_key=f"S|{i}|a",
                sheet="S",
                row=i,
                label=label,
                series=[dict(axis_id="a", values=values)],
            )
            for i, (label, values) in enumerate(self.rows, 2)
        ]
        periods = [dict(col=i + 2, period_key=p[:4], text=p) for i, p in enumerate(self.periods)]
        return dict(
            axes=[dict(id="a", sheet="S", header_row=1, periods=periods)],
            blocks=[dict(sheet="S", rows=rows)],
        )

    async def get_graph(self, job):
        return {"links": []}

    async def trace(self, job, address, **kwargs):
        return {"nodes": []}


async def check(periods, codes, today, rows=ROWS):
    audit._cache.clear()
    result = await audit.check(
        parser=Parser(periods, rows), llm=None, job_id="j", codes=codes, analysis_date=today
    )
    return {item["code"]: item for item in result["checks"]}


CODES = ["F01", "F03", "F07", "F08", "F10", "F11", "F12", "F14"]
YEARS = ["2020", "2021", "2022", "2023"]


@pytest.mark.parametrize(
    "today",
    [datetime.date(2026, 1, 1), datetime.date(2019, 1, 1), datetime.date(2022, 6, 1)],
    ids=["all_past", "all_future", "mixed"],
)
async def test_unmarked_book_keeps_signals_and_never_says_fact(today):
    found = await check(YEARS, CODES, today)
    assert "минимум 0.80 в 2021" in found["F07"]["detail"]
    for code in ("F01", "F03", "F08"):
        assert found[code]["status"] == c.SIGNAL, code
        assert "2021" in found[code]["detail"], code
    assert "DSCR 0.80 в 2021" in found["F14"]["detail"]
    for code, item in found.items():
        assert not MARKED_ONLY.search(item["detail"]), (code, item["detail"])


async def test_passed_period_without_mark_is_called_neutrally():
    found = await check(YEARS, ["F10"], datetime.date(2026, 1, 1), [("Проценты", [1, 2, 3, 4])])
    assert "последний прошедший период 2023 (в книге фактом не помечен)" in found["F10"]["detail"]


async def test_marked_book_speaks_of_fact_and_forecast():
    periods = ["2020A", "2021A", "2025E", "2026E"]
    found = await check(periods, ["F03", "F10"], datetime.date(2024, 6, 1))
    assert "на горизонте прогноза" in found["F03"]["detail"]
    assert "в факте: 1 (2021)" in found["F03"]["detail"]
    # Убыток помеченного факта сигналом прогноза не становится.
    assert found["F03"]["status"] == c.CALC


async def test_jump_into_the_only_period_after_today_is_compared():
    """Переход из прошедшего года в текущий не теряется, когда впереди один период."""
    rows = [("Выручка", [100, 101, 102, 300])]
    found = await check(YEARS, ["F11"], datetime.date(2023, 6, 1), rows)
    assert found["F11"]["status"] == c.SIGNAL
    assert "2023" in found["F11"]["detail"]


async def test_every_dscr_below_one_is_named_without_a_threshold():
    rows = [("DSCR", [0.9, 0.8, 1.6, 1.7])]
    found = await check(YEARS, ["F07"], datetime.date(2026, 1, 1), rows)
    assert "меньше 1: 2020" in found["F07"]["detail"]
