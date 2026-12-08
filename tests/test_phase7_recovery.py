import time

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.clients.fas import FasClient, FasError, FasOperationHeld, FasPending
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.settings import Settings
from finance_context_agent.turn import new_turn_input, run_config
from tests.fakes import FakeParser, ScriptedModel
from tests.test_api import _app
from tests.test_ask_user import _ask, _config, _missing, _reply
from tests.test_ask_user import _fas as _decision_fas
from tests.test_ask_user import _graph as _decision_graph
from tests.test_ask_user import _ranker as _decision_ranker
from tests.test_file_intake import KEY_LC, _bearer, _part, _send, _settings, _state, _with_file
from tests.test_metric_turn import JOB, QUESTION, _analysis, _fas, _ranker, _ratio


async def test_ready_analysis_is_consumed_when_its_question_reaches_the_checkpoint(monkeypatch):
    fas = _decision_fas()
    fas.hold_op = True
    looked_up = []

    async def get_saved_result(user, job_id, analysis_id):
        looked_up.append((job_id, analysis_id))
        return _missing()  # Сохранённый снимок a0 не меняется после принятия решения.

    monkeypatch.setattr(fas, "get_analysis", get_saved_result)
    graph, config = _decision_graph(fas, _decision_ranker()), _config()
    await _ask(graph, config)
    fas.hold_op = False
    fas.op_status = "succeeded"
    fas.op_body = {"analysis_id": "a0"}

    await graph.ainvoke(new_turn_input("", JOB), config, durability="sync")
    paused = await graph.aget_state(config)
    assert paused.next == ("ask_user",)
    assert paused.values["pending_op"] == {}
    answered = await _reply(graph, "1", config)
    assert "1.88" in answered.values["draft"]
    assert not answered.next
    assert answered.values["pending_op"] == {}
    assert looked_up == [(JOB, "a0")]


async def test_two_graph_instances_reuse_a_pending_analysis_checkpoint():
    parser = FakeParser()
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    saver = InMemorySaver()
    registry = MemoryBookRegistry({owner_key("local", "local"): [JOB]})
    settings = Settings(_env_file=None)
    config = run_config("reopen")

    def graph(ranker):
        return build_graph(
            parser, ScriptedModel(), saver, settings, registry=registry, ranker=ranker, fas=fas,
        )

    fas.hold_op = True
    before = graph(_ranker())
    await before.ainvoke(new_turn_input(QUESTION, JOB), config, durability="sync")
    old = (await before.aget_state(config)).values["pending_op"]
    fas.hold_op = False
    fas.op_status = "succeeded"
    fas.op_body = {"analysis_id": "analysis-fixture"}
    after = graph(None)
    await after.ainvoke(new_turn_input("", JOB), config, durability="sync")
    final = (await after.aget_state(config)).values
    assert "1.50" in final["draft"]
    assert final["pending_op"] == {}
    assert [call["key"] for call in fas.ratio_calls] == [old["idempotency_key"]]


async def test_ready_book_load_survives_timeout_starting_the_analysis(monkeypatch):
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    registry = MemoryBookRegistry({owner_key("local", "local"): [JOB]})
    graph = build_graph(
        FakeParser(), ScriptedModel(), InMemorySaver(), Settings(_env_file=None),
        registry=registry, ranker=_ranker(), fas=fas,
    )
    ratios = fas.ratios
    keys = []

    async def interrupted(user, job_id, metrics, *, key):
        keys.append(key)
        if len(keys) == 1:
            raise FasOperationHeld("load-1", time.time(), book_load=True, request_key=key)
        if len(keys) == 2:
            raise FasPending(504, "operation_running")
        return await ratios(user, job_id, metrics, key=key)

    monkeypatch.setattr(fas, "ratios", interrupted)
    config = run_config("reopen-cold-book")
    await graph.ainvoke(new_turn_input(QUESTION, JOB), config, durability="sync")
    fas.op_status = "succeeded"
    await graph.ainvoke(new_turn_input("", JOB), config, durability="sync")
    waiting = (await graph.aget_state(config)).values
    assert waiting["pending_op"]["op_id"] == "load-1"
    await graph.ainvoke(new_turn_input("", JOB), config, durability="sync")
    final = (await graph.aget_state(config)).values
    assert "1.50" in final["draft"]
    assert final["pending_op"] == {}
    assert len(keys) == 3
    assert keys[1] == keys[2] == FasClient.ratios_after_load_key(keys[0], "load-1")


async def test_cold_load_to_analysis_keeps_the_scope_of_a_compound_question(monkeypatch):
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    registry = MemoryBookRegistry({owner_key("local", "local"): [JOB]})
    graph = build_graph(
        FakeParser(), ScriptedModel(), InMemorySaver(), Settings(_env_file=None),
        registry=registry, ranker=_ranker(), fas=fas,
    )
    seen = []

    async def hold(user, job_id, metrics, *, key):
        seen.append(key)
        if len(seen) == 1:
            raise FasOperationHeld("load-1", time.time(), book_load=True, request_key=key)
        raise FasOperationHeld("analysis-1", time.time())

    monkeypatch.setattr(fas, "ratios", hold)
    config = run_config("reopen-compound")
    await graph.ainvoke(new_turn_input(QUESTION, JOB), config, durability="sync")
    checkpoint = (await graph.aget_state(config)).values["pending_op"]
    full_question = f"{QUESTION} И покажи остаток долга."
    await graph.aupdate_state(config, {"pending_op": {
        **checkpoint, "for_question": full_question, "metric_question": QUESTION,
        "other_parts": True,
    }}, as_node="check")
    fas.op_status = "succeeded"
    await graph.ainvoke(new_turn_input(full_question, JOB), config, durability="sync")
    held = (await graph.aget_state(config)).values["pending_op"]
    assert held["op_id"] == "analysis-1"
    assert held["for_question"] == full_question
    fas.op_body = {"analysis_id": "analysis-fixture"}
    await graph.ainvoke(new_turn_input("", JOB), config, durability="sync")
    final = (await graph.aget_state(config)).values
    assert "1.50" in final["draft"]
    assert "pending_other_parts" in final["gaps"]
    assert final["pending_op"] == {}


async def test_status_get_does_not_retry_in_the_foreground():
    seen = []

    async def handler(request):
        seen.append(request)
        if len(seen) == 1:
            return httpx.Response(429, headers={"Retry-After": "0.1"})
        return httpx.Response(200, json={"status": "running"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fas = FasClient("http://fas", client=client)
        with pytest.raises(FasError) as caught:
            await fas.get_operation("u", "op")
    assert caught.value.status == 429
    assert len(seen) == 1


async def test_two_pending_builds_can_be_delivered_in_order_in_one_chat():
    parser = FakeParser()
    parser.upload_ids = {"first.xlsx": "job-first", "second.xlsx": "job-second"}
    parser.upload_status = "queued"
    parser.status_scripts = {"job-first": ["running"], "job-second": ["running"]}
    app, graph = _app(parser, ScriptedModel(), _settings())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(
            client, _with_file("", _part("first.xlsx"), _part("second.xlsx")), _bearer(KEY_LC),
        )
        assert response.status_code == 200
        stored = (await _state(graph, "librechat", "alice"))["pending_op"]
        assert stored["job_id"] == "job-first"
        assert [item["job_id"] for item in stored["queue"]] == ["job-second"]

        parser.status_scripts = {"job-first": ["succeeded"], "job-second": ["succeeded"]}
        assert (await _send(client, "", _bearer(KEY_LC))).status_code == 200
        assert (await _state(graph, "librechat", "alice"))["pending_op"]["job_id"] == "job-second"
        assert (await _send(client, "", _bearer(KEY_LC))).status_code == 200
        final = await _state(graph, "librechat", "alice")
        assert final["pending_op"] == {}
        assert final["job_id"] == "job-second"
