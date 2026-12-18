import time

import pytest

from finance_context_agent.clients.fas import FasError, FasOperationHeld, FasPending
from tests import test_metric_row as mixed
from tests import test_metric_turn as metric


@pytest.mark.parametrize(("error", "gap"), [
    (FasOperationHeld("op-ordinary", time.time()), "fas_pending:dscr"),
    (FasPending(429, "rate_limited"), "fas_rate_limited:dscr"),
    (FasError(500, "internal_error", unavailable=True), "fas_unavailable:dscr"),
])
async def test_selected_metric_failure_cannot_be_completed_by_unrelated_row(error, gap):
    fas = metric._fas()

    async def unavailable(*_args, **_kwargs):
        raise error

    fas.ratios = unavailable
    snap = await metric._turn(
        metric._graph(fas, metric._ranker(), parser=metric._row_book()),
        "Какой DSCR? EBITDA",
    )
    assert snap.values["satisfactory"] is False
    assert gap in snap.values["gaps"]
    assert not snap.values["citations"]
    if isinstance(error, FasOperationHeld):
        assert snap.values["pending_op"]["op_id"] == "op-ordinary"
    if error.status == 429:
        assert "занят" in snap.values["draft"]
        assert "загружает книгу" not in snap.values["draft"]


@pytest.mark.parametrize(("error", "gap"), [
    (FasOperationHeld("op-mixed", time.time()), "fas_pending:dscr"),
    (FasPending(429, "rate_limited"), "fas_rate_limited:dscr"),
    (FasError(500, "internal_error", unavailable=True), "fas_unavailable:dscr"),
])
@pytest.mark.parametrize("router", [False, True])
async def test_independent_row_and_its_own_period_survive_metric_failure(error, gap, router):
    fas = mixed._fas()

    async def unavailable(*_args, **_kwargs):
        raise error

    fas.ratios = unavailable
    question = "DSCR за 2026 и Total Revenue за 2030"
    if router:
        snap = await mixed._ask(mixed._graph(mixed._ranker("dscr"), fas), question)
    else:
        snap = await metric._turn(
            metric._graph(fas, metric._ranker(), parser=mixed._book()), question,
        )
    text = snap.values["draft"]
    assert "| Total Revenue | 2030 | 333 |" in text
    assert "| 2026 | 1.26 |" not in text
    assert gap in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    if isinstance(error, FasOperationHeld):
        assert snap.values["pending_op"]["op_id"] == "op-mixed"
