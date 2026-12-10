"""Exercise real graph transitions under individual synthetic model faults."""

import httpx
import pytest

from finance_context_agent.clients.llm import ModelError
from tests.fakes import FakeRanker, ScriptedModel
from tests.test_graph import _graph, _turn, _two_rows


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["numeric", "formula", "inputs"])
@pytest.mark.parametrize("status", [422, 502, None], ids=["4xx", "5xx", "timeout"])
async def test_each_call_on_simple_read_paths_is_fault_injected(shape, status, caplog):
    # Frozen synthetic inputs describe an intent, not the implementation's menu shape.
    questions = {
        "numeric": "Покажи показатель за 2028",
        "formula": "Покажи формулу показателя за 2028",
        "inputs": "Какие исходные ячейки показателя за 2028?",
    }

    class Ranker(FakeRanker):
        calls_seen = 0

        def inject(self):
            self.calls_seen += 1
            if self.calls_seen != chosen_call:
                return
            if status is None:
                raise ModelError("timeout") from httpx.ReadTimeout("from fake")
            raise ModelError("from fake", status=status)

        async def choose(self, *args, **kwargs):
            self.inject()
            return await super().choose(*args, **kwargs)

        async def choose_many(self, *args, **kwargs):
            self.inject()
            return await super().choose_many(*args, **kwargs)

    async def run():
        ranker = Ranker()
        model = ScriptedModel().push_text("Уточните строку.").push_text("Уточните строку.")
        snap = await _turn(_graph(_two_rows(), model, ranker), questions[shape])
        return ranker.calls_seen, snap.values

    chosen_call = 0
    count, _ = await run()
    assert count >= 2
    for chosen_call in range(1, count + 1):
        caplog.clear()
        actual, snap = await run()
        assert actual >= chosen_call
        assert snap["satisfactory"] is False
        assert any(gap.startswith("clm_unavailable:") for gap in snap["gaps"])
        assert "clm unavailable step=" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [422, 502, None], ids=["4xx", "5xx", "timeout"])
async def test_metric_anchor_fault_is_not_a_missing_period(status, caplog, monkeypatch):
    from tests.test_period_classes import _ask, real_axes

    delegate = FakeRanker.choose_many

    async def choose_many(self, state, questions):
        if "anchor" in questions:
            if status is None:
                raise ModelError("timeout") from httpx.ReadTimeout("from fake")
            raise ModelError("from fake", status=status)
        return await delegate(self, state, questions)

    monkeypatch.setattr(FakeRanker, "choose_many", choose_many)
    snap, _ = await _ask("DSCR на третьей неделе", axes=real_axes("monthly"))
    assert snap.values["satisfactory"] is False
    assert "clm_unavailable:period_anchor" in snap.values["gaps"]
    assert not any(gap.startswith("period_anchor_none:") for gap in snap.values["gaps"])
    assert "clm unavailable step=period_anchor" in caplog.text


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["greeting", "shelf", "read_tool"])
@pytest.mark.parametrize("status", [422, 502, None], ids=["4xx", "5xx", "timeout"])
async def test_each_llm_call_returns_typed_api_failure(shape, status):
    from tests.test_api import JOB, MODEL_QUESTION, _app, _payload, _ready, _shelf_parser

    class Model(ScriptedModel):
        seen_count = 0

        async def complete(self, *, messages, tools=None):
            self.seen_count += 1
            if self.seen_count == chosen_call:
                if status is None:
                    raise ModelError("timeout") from httpx.ReadTimeout("from fake")
                raise ModelError("from fake", status=status)
            return await super().complete(messages=messages, tools=tools)

    async def run():
        model = Model()
        parser = _shelf_parser()
        payload = _payload("Какие книги у меня есть?")
        if shape == "shelf":
            model.push_tools([{"name": "list_books", "arguments": {}}])
        elif shape == "greeting":
            payload = _payload("Здравствуйте")
        else:
            _ready(parser)
            payload = _payload(MODEL_QUESTION, job_id=JOB)
            model.push_tools([{
                "name": "read_cells",
                "arguments": {"row_keys": ["row-dscr"], "periods": ["2030"]},
            }])
        model.push_text("Готово.")
        app, _ = _app(parser, model)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://agent"
        ) as client:
            response = await client.post("/v1/chat/completions", json=payload)
        return model.seen_count, response

    chosen_call = 0
    count, response = await run()
    assert response.status_code == 200
    assert count == (1 if shape == "greeting" else 2)
    for chosen_call in range(1, count + 1):
        actual, response = await run()
        assert actual == chosen_call
        assert response.status_code == 503
        assert response.json() == {"error": "upstream_unavailable"}
