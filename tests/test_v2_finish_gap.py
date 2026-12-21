"""An explicit gap must not capture the analyst's next independent request."""

import httpx
import pytest

from finance_context_agent.v2 import admission
from tests.test_v2_admission import state
from tests.test_v2_intent_safety import report_gap
from tests.test_v2_scope_dialogue import (
    LABEL,
    OPEN,
    YEARS,
    Annual,
    Gateway,
    MemorySaver,
    action,
    application,
    finish,
    read,
    send,
)


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_reported_gap_does_not_capture_the_next_request(wire):
    question = "Когда за 2023–2027 годы EBITDA без субсидий была на нижней отметке?"
    query = dict(
        rows=[dict(label=LABEL, sheet="Баланс")],
        periods=YEARS,
        task=[dict(quote=question, periods=YEARS, label=LABEL)],
    )
    gateway = Gateway(
        [
            action(wire, "read_table", query, "attempt"),
            report_gap(wire, question),
            *read(wire),
            finish(wire, []),
        ]
    )
    app = application(Annual(reverse=wire == "json"), gateway, MemorySaver(), wire)
    stopped = await send(app, question, "unknown")
    assert not stopped["satisfactory"] and not stopped["citations"]
    assert not stopped["awaiting_user"]
    result = await send(app, OPEN, "display")
    assert result["satisfactory"]
    assert {c["period_id"] for c in result["citations"]} == set(YEARS)
    assert {c["label"] for c in result["citations"]} == {LABEL}


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("needs_calculation", [False, True])
async def test_resume_rechecks_old_approval_of_a_series(wire, needs_calculation, monkeypatch):
    class Pause(Gateway):
        async def complete(self, *, messages, tools=None):
            if "Независимо проверь" in messages[0]["content"]:
                raise RuntimeError("stopped before verification")
            return await super().complete(messages=messages, tools=tools)

    current = admission.interpret

    def prior_contract(*args, **kwargs):
        # This checkpoint predates operation evidence and recognized neither
        # the comparison nor the need to pick a year. Issue a real finish token.
        req = current(*args, **kwargs)
        req.pop("operation_evidence")
        req["operations"] = []
        return req

    parser, saver = Annual(reverse=wire == "json"), MemorySaver()
    question = "В каком году EBITDA без субсидий была меньше всего за 2023–2027 годы?"
    if not needs_calculation:
        question = OPEN
    query = dict(rows=[dict(label=LABEL, sheet="Баланс")], periods=YEARS)
    model = Pause([action(wire, "read_table", query, "read"), finish(wire, [])])
    with monkeypatch.context() as patch:
        patch.setattr(admission, "interpret", prior_contract)
        with pytest.raises((RuntimeError, httpx.HTTPStatusError)):
            await send(application(parser, model, saver, wire), question, "restart")
    saved = state(saver)
    assert saved["outcome"] == "verify" and saved["call"]["checked_version"]
    assert "operation_evidence" not in saved["task"]["requirements"][0]
    result = await send(application(parser, Gateway([]), saver, wire), question, "restart")
    if needs_calculation:
        assert not result["satisfactory"] and not result["citations"]
        assert "v2:unverified_saved_task" in result["gaps"]
    else:
        assert result["satisfactory"] and len(result["citations"]) == len(YEARS)
