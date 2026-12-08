import time

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.clients.fas import FasClient, FasError, FasOperationHeld, FasPending
from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.parser import ParserClient
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.pending_op import make_op, merge_pending
from finance_context_agent.settings import Settings
from finance_context_agent.turn import new_turn_input, run_config
from tests.fakes import FakeParser, FakeRanker, ScriptedModel
from tests.test_anchors import PROJECT
from tests.test_api import _app
from tests.test_ask_user import _ask, _config, _missing, _reply
from tests.test_ask_user import _fas as _decision_fas
from tests.test_ask_user import _graph as _decision_graph
from tests.test_ask_user import _ranker as _decision_ranker
from tests.test_file_intake import KEY_LC, _bearer, _part, _send, _settings, _state, _with_file
from tests.test_metric_turn import JOB, QUESTION, _analysis, _fas, _ranker, _ratio
from tests.test_period_ask import _fas as _period_fas
from tests.test_period_ask import _pick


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


@pytest.mark.parametrize(
    "reason", ["failed", "unavailable", "timeout", "none", 404, 422, 408, 429, 500, 502, 503, 504]
)
async def test_ready_analysis_is_retryable_only_after_a_period_selection_failure(
    monkeypatch, reason
):
    parser = FakeParser()
    parser.axes = PROJECT
    fas = _period_fas({"Y5": 1.5})
    fas.op_status = "succeeded"
    fas.op_body = {"analysis_id": "analysis-fixture"}
    saved_results = []
    actual_get = fas.get_analysis

    async def get_saved_result(user, job_id, analysis_id):
        saved_results.append((job_id, analysis_id))
        return await actual_get(user, job_id, analysis_id)

    monkeypatch.setattr(fas, "get_analysis", get_saved_result)
    ranker = FakeRanker()
    real_choose = ranker.choose_many

    async def fail_once(state, questions):
        if "anchor" in questions:
            raise ModelError("temporary ranker failure")
        return await real_choose(state, questions)

    if reason == "timeout" or isinstance(reason, int):
        real_axes = parser.get_axes
        timed_out = False

        async def axes_once(job_id):
            nonlocal timed_out
            if not timed_out:
                timed_out = True
                if reason == "timeout":
                    raise httpx.ReadTimeout("axes temporarily unavailable")
                transport = httpx.MockTransport(
                    lambda request: httpx.Response(reason, json={"error": "fixture"})
                )
                async with AsyncClient(transport=transport) as client:
                    return await ParserClient("http://mock-parser", client=client).get_axes(job_id)
            return await real_axes(job_id)

        monkeypatch.setattr(parser, "get_axes", axes_once)
    elif reason == "failed":
        monkeypatch.setattr(ranker, "choose_many", fail_once)
    elif reason == "none":
        ranker.push_answers({"anchor": ("none", {"none": 0.9, "a1": 0.05})})
    saver = InMemorySaver()
    settings = Settings(_env_file=None)
    registry = MemoryBookRegistry({owner_key("local", "local"): [JOB]})
    config = run_config("reopen-period")

    def graph(chooser):
        return build_graph(
            parser, ScriptedModel(), saver, settings, registry=registry, ranker=chooser, fas=fas,
        )

    ready = make_op(
        "analysis", job_id=JOB, op_id="test-analysis-op", started_at=time.time(),
        idempotency_key="test-key", for_question="Какой DSCR в год начала погашения?",
    )
    ready["metric"] = "dscr"
    other = make_op("book_build", job_id="job-other", started_at=time.time())
    ready = merge_pending(ready, other)
    before = graph(None if reason == "unavailable" else ranker)
    await before.aupdate_state(config, {"job_id": JOB, "pending_op": ready}, as_node="check")
    await before.ainvoke(new_turn_input("", JOB), config, durability="sync")
    first = (await before.aget_state(config)).values
    expected_gap = {
        "timeout": "period_axes_unavailable:timeout",
        404: "period_axes_unavailable:not_found",
        422: "period_axes_unavailable:error",
    }.get(
        reason,
        "period_axes_unavailable:retryable_http"
        if isinstance(reason, int) else f"period_anchor_{reason}:",
    )
    assert any(gap.startswith(expected_gap) for gap in first["gaps"])
    assert first["satisfactory"] is False
    if reason in {"none", 404, 422}:
        assert "Расчёт сохранён." not in first.get("unmet_note", "")
        assert first["pending_op"]["job_id"] == "job-other"
        assert not fas.ratio_calls
        return

    assert first["pending_op"] == ready
    assert "Расчёт сохранён." in first["unmet_note"]
    retry = graph(FakeRanker().push_answers(_pick(PROJECT, "flag_first:repayment start date")))
    await retry.ainvoke(new_turn_input("", JOB), config, durability="sync")
    final = (await retry.aget_state(config)).values
    assert "| Y5 | 1.50 |" in final["draft"]
    assert final["satisfactory"] is True
    assert final["pending_op"]["job_id"] == "job-other"
    assert saved_results == [(JOB, "analysis-fixture")] * 2
    assert not fas.ratio_calls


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
