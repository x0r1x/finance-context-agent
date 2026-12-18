"""Контракт API поиска строки с большим каталогом и подставной CLM."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from tests.fakes import ScriptedModel, observation, year_axes
from tests.test_api import JOB, _app, _payload
from tests.test_row_candidates import _TARGET, _catalog
from tests.test_row_meaning import _ranker, _row_calls


@pytest.mark.parametrize("choose_none", [False, True])
async def test_chat_completion_for_a_shortlist_from_a_large_book(choose_none: bool) -> None:
    parser = _catalog(701)
    parser.jobs = [{"job_id": JOB, "source_filename": "service-plan.xlsx"}]
    parser.axes = year_axes()
    parser.rows[JOB][-1]["axis_ids"] = ["forecast"]
    parser.observations[(JOB, "wanted")] = [
        observation("wanted", "2030", "412", "C701", label=_TARGET)
    ]
    ranker = _ranker("__row_none__") if choose_none else _ranker(_TARGET, 0.9)
    model = ScriptedModel()
    if choose_none:
        model.push_text("")
    app, _graph = _app(parser, model, ranker=ranker)

    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await client.post(
            "/v1/chat/completions",
            json=_payload("Сколько начисленных сервисных сборов за 2030 год?"),
        )

    assert len(model.seen) == int(choose_none)
    assert response.status_code == 200
    reply = response.json()
    assert reply["object"] == "chat.completion"
    text = reply["choices"][0]["message"]["content"]
    calls = _row_calls(ranker)
    menu = calls[0]["questions"]["row"]
    assert set(menu) == {_TARGET, "Начисленные сервисные пени", "__row_none__"}
    if choose_none:
        assert len(calls) == 1
        assert reply["satisfactory"] is False
        assert "row_candidates_unconfirmed" in reply["gaps"]
        assert "Уточните" in text
        assert "412" not in text
        assert reply["citations"] == []
    else:
        assert len(calls) == 2
        assert list(calls[1]["questions"]) == ["verify"]
        assert reply["satisfactory"] is True
        assert "412" in text
        assert [citation["cell"] for citation in reply["citations"]] == ["C701"]

async def test_chat_completion_after_empty_shortlist_translates_and_verifies_original() -> None:
    parser = _catalog(651)
    parser.jobs = [{"job_id": JOB, "source_filename": "service-plan.xlsx"}]
    parser.axes = year_axes()
    parser.rows[JOB][-1].update(label="Service revenue", axis_ids=["forecast"])
    parser.observations[(JOB, "wanted")] = [
        observation("wanted", "2030", "412", "C701", label="Service revenue")
    ]
    question = "Какова выручка от услуг за 2030 год?"
    ranker = _ranker(None, .94)
    model = ScriptedModel().push_text("Service revenue")
    app, _ = _app(parser, model, ranker=ranker)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await client.post("/v1/chat/completions", json=_payload(question))
    assert response.status_code == 200
    reply = response.json()
    assert reply["satisfactory"] is True
    assert [citation["cell"] for citation in reply["citations"]] == ["C701"]
    assert "412" in reply["choices"][0]["message"]["content"]
    assert len(model.seen) == len(_row_calls(ranker)) == 1
    assert question in _row_calls(ranker)[0]["state"]
