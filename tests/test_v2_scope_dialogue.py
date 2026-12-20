"""A whole saved-selection dialogue over the public API with a scripted, fallible planner."""

import json

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.app import create_app
from finance_context_agent.clients.registry import MemoryBookRegistry
from finance_context_agent.settings import Settings
from finance_context_agent.v2.graph import build_v2_graph
from tests.test_v2_data import Parser, point
from tests.test_v2_engine import Gateway, Legacy, Lock
from tests.test_v2_task_scope import action

YEARS = [str(i) for i in range(2023, 2028)]
LABEL = "EBITDA без субсидий"
OPEN = "Покажи EBITDA без субсидий за 2023–2027 годы."
LOW = "Убери первые два прогнозных года. Где минимум?"
HIGH = "А максимум на тех же годах?"
UNDO = "Верни все годы. Какой минимум?"


class Annual(Parser):
    def __init__(self, first=100, last=110, reverse=False):
        super().__init__()
        self.rows = [dict(row_key="b", label=LABEL, sheet="Баланс", axis_ids=["fy"])]
        self.cells = dict(zip(YEARS, "WYTCB" if reverse else "DEFGH", strict=True))
        for key, val in zip(YEARS, [first, 120, 65, 90, last], strict=True):
            self.cells[key] += "27" if reverse else "12"
            self.obs.append(
                point(
                    key,
                    self.cells[key],
                    None if val is None else str(val),
                    status="empty" if val is None else "cached",
                    scale="m",
                    factor=1000000,
                )
                | {
                    "label": LABEL,
                    "scenario": "actual" if key == "2023" else "forecast",
                    "timeline": {
                        "axis_id": "fy",
                        "start_date": f"{key}-01-01",
                        "end_date": f"{key}-12-31",
                    },
                }
            )
        if reverse:
            self.obs.reverse()

    async def get_axes(self, job):
        result, version = await super().get_axes(job)
        result["axes"][0]["periods"] = [
            {"period_key": o["period_id"], **o["timeline"], "flags": {o["scenario"]: True}}
            for o in self.obs
        ]
        return result, version


def application(parser, gateway, saver, wire, profile="scope"):
    registry = MemoryBookRegistry({"local:local": ["b1", "b2"]})
    cfg = Settings(
        _env_file=None,
        agent_engine="v2",
        v2_tool_mode=wire,
        v2_compute_mode=profile,
        auth_disabled=True,
    )
    graph = build_v2_graph(parser, gateway, saver, cfg, registry=registry)
    return create_app(cfg, graph=Legacy(), v2_graph=graph, registry=registry, lock=Lock())


async def send(app, text, key, *, thread="series", job="b1"):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://fca.test"
    ) as client:
        r = await client.post(
            "/v1/chat/completions",
            headers={"Idempotency-Key": key},
            json={
                "thread_id": thread,
                "job_id": job,
                "messages": [{"role": "user", "content": text}],
            },
        )
        r.raise_for_status()
        return r.json()


def focus(messages):
    return json.loads(messages[1]["content"])["confirmed_focus"]


def previous(messages):
    return json.loads(messages[-1]["content"])


def finish(wire, results):
    def done(messages):
        out = previous(messages)
        results.append(out)
        refs = out.get("fact_refs", [])
        q = json.loads(messages[1]["content"])["question"]
        parts = [{"quote": q, "refs": refs, "missing": not refs}]
        return action(wire, "finish", {"parts": parts}, "end")

    return done


def read(wire):
    def series(messages):
        [row] = previous(messages)["data"]["rows"]
        args = {"row_ref": row["ref"], "periods": YEARS[::-1]}
        return action(wire, "read_series", args, "series")

    args = {"query": LABEL, "task": [{"quote": OPEN, "periods": YEARS, "label": LABEL}]}
    return [action(wire, "find_rows", args, "find"), series]


def reduce(wire, op, *, exclude=False, parent=False):
    def aggregate(messages):
        current = focus(messages)
        ref = current["scopes"][0]
        args = {
            "scope": ref["parent_ref" if parent else "scope_ref"],
            "expr": {op: ref["series_ref"]},
        }
        if exclude:
            [two] = current["parameters"]
            rule = {"first": two, "by": "year", "from": "calendar", "where": {"phase": "forecast"}}
            args["select"] = [{"exclude": rule}]
        return action(wire, "compute", args, "reduce")

    return aggregate


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "first,last,reverse", [(100, 110, False), (75, 110, True), (100, 90, True)]
)
async def test_scope_roundtrip_and_replay(wire, first, last, reverse):
    parser, saver, results = Annual(first, last, reverse), MemorySaver(), []
    done = finish(wire, results)
    gateway = Gateway([*read(wire), done, reduce(wire, "min", exclude=True), done])
    app = application(parser, gateway, saver, wire)
    original = await send(app, OPEN, "open")
    assert original["satisfactory"] and len(original["citations"]) == 5
    low = await send(app, LOW, "filter")
    assert low["satisfactory"], (low, results[-1])
    assert {c["cell"] for c in low["citations"]} == {
        parser.cells[k] for k in ("2023", "2026", "2027")
    }
    root = results[0]["data"]["refs"]
    result = results[1]["data"]
    child = result["refs"]
    assert child["scope_ref"] != child["parent_ref"] == root["scope_ref"]
    assert result["coverage"]["used"] == ["2023", "2026", "2027"]
    assert set(result["coverage"]["excluded"]) == {"2024", "2025"}
    assert not result["coverage"]["unknown"]
    assert result["value"] == str(min(first, 90) * 1000000)
    assert set(result["periods"]) == (
        {"2023"} if first == 75 else {"2026", "2027"} if last == 90 else {"2026"}
    )
    # Restart, changing the preferred interface for NEW chats only.
    gateway = Gateway([reduce(wire, "max"), done, reduce(wire, "min", parent=True), done])
    app = application(parser, gateway, saver, wire, "refs")
    again = await send(app, LOW, "filter")
    assert again["citations"] == low["citations"] and not gateway.history
    high = await send(app, HIGH, "max")
    assert high["satisfactory"]
    assert results[2]["data"]["value"] == str(max(first, last) * 1000000)
    high_refs = results[2]["data"]["refs"]
    assert high_refs["scope_ref"] == child["scope_ref"]
    assert high_refs["result_ref"] != child["result_ref"]
    restored = await send(app, UNDO, "restore")
    assert restored["satisfactory"] and len(restored["citations"]) == 5
    assert results[3]["data"]["value"] == "65000000"
    assert results[3]["data"]["refs"]["scope_ref"] == root["scope_ref"]
    assert parser.lookups == 1


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_gap_visible_even_when_gateway_approves(wire):
    results = []
    done = finish(wire, results)

    def proposal(messages):
        data = previous(messages)["data"]
        refs = data["rows"][0]["refs"]
        [count] = focus(messages)["parameters"]
        rule = {"first": count, "from": "calendar", "by": "year", "where": {"phase": "forecast"}}
        args = {
            "scope": refs["scope_ref"],
            "select": [{"exclude": rule}],
            "expr": {"min": refs["series_ref"]},
        }
        return action(wire, "compute", args, "min")

    args = {"rows": [{"sheet": "Баланс", "label": LABEL}], "periods": YEARS}
    gateway = Gateway([action(wire, "read_table", args, "read"), proposal, done])
    app = application(Annual(first=None), gateway, MemorySaver(), wire)
    result = await send(app, LOW, "missing")
    assert not result["satisfactory"]
    assert results[0]["status"] == "partial"
    assert "2023" in results[0]["data"]["coverage"]["unknown"]
    assert "2023" in result["choices"][0]["message"]["content"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "question,parent",
    [(HIGH, True), ("Сними исключение и верни минимум.", False), ("Undo the filter", False)],
)
async def test_wrong_generation_does_not_change_focus(wire, question, parent):
    results = []
    done = finish(wire, results)
    model = Gateway(
        [
            *read(wire),
            done,
            reduce(wire, "min", exclude=True),
            done,
            reduce(wire, "max", parent=parent),
            done,
            reduce(wire, "max"),
            done,
        ]
    )
    app = application(Annual(), model, MemorySaver(), wire)
    await send(app, OPEN, "open")
    await send(app, LOW, "low")
    rejected = await send(app, question, "wrong")
    assert not rejected["satisfactory"] and not rejected["citations"]
    assert results[-1]["status"] == "ambiguous"
    assert (await send(app, HIGH, "retry"))["satisfactory"]
    assert results[-1]["data"]["value"] == "110000000"


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("change", ["book", "thread", "publication"])
async def test_saved_scope_requires_the_same_identity(wire, change):
    results, parser = [], Annual()
    done = finish(wire, results)
    gateway = Gateway([*read(wire), done])
    app = application(parser, gateway, MemorySaver(), wire)
    await send(app, OPEN, "open")
    refs = results[0]["data"]["refs"]
    stale = {"scope": refs["scope_ref"], "expr": {"max": refs["series_ref"]}}
    gateway.replies.extend([action(wire, "compute", stale, "reuse"), done])
    if change == "publication":
        parser.etag = "new-publication"
    if change == "book":
        with pytest.raises(httpx.HTTPStatusError) as error:
            await send(app, HIGH, "reuse", job="b2")
        assert error.value.response.status_code == 409
        assert "job_mismatch" in error.value.response.text
        assert len(gateway.replies) == 2
        return
    other = await send(
        app,
        HIGH,
        "reuse",
        thread="other" if change == "thread" else "series",
    )
    assert not other["satisfactory"] and not other["citations"]


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_verified_exclusion_can_remove_an_endpoint_of_a_window(wire):
    results = []
    done = finish(wire, results)

    def select(messages):
        current = focus(messages)
        [window, two] = sorted(
            current["parameters"], key=lambda k: current["parameters"][k]["unit"]
        )
        [ref] = current["scopes"]
        args = {
            "scope": ref["scope_ref"],
            "select": [
                {"keep": {"periods": window}},
                {
                    "exclude": {
                        "first": two,
                        "by": "year",
                        "from": "selection",
                        "where": {"phase": "forecast"},
                    }
                },
            ],
            "expr": {"min": ref["series_ref"]},
        }
        return action(wire, "compute", args, "window")

    app = application(Annual(), Gateway([*read(wire), done, select, done]), MemorySaver(), wire)
    await send(app, OPEN, "open")
    q = "Без первых двух прогнозных лет внутри окна 2025–2027. Где минимум?"
    answer = await send(app, q, "window")
    assert answer["satisfactory"], (results[-1], answer)
    assert [c["cell"] for c in answer["citations"]] == ["H12"]
    assert results[-1]["data"]["value"] == "110000000"


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("selected", [False, True])
@pytest.mark.parametrize("with_task", [False, True])
async def test_scenario_must_come_from_the_question(wire, selected, with_task):
    class Competing(Annual):
        async def get_axes(self, job):
            result, version = await super().get_axes(job)
            result["axes"][0]["periods"] = [
                {"period_key": key, **obs["timeline"], "flags": {obs["phase"]: True}}
                for key, obs in zip(YEARS, self.obs[:5], strict=True)
            ]
            return result, version

    parser = Competing()
    for obs in parser.obs:
        obs["phase"], obs["scenario"] = obs["scenario"], "base"
    parser.obs.append(
        {
            **parser.obs[2],
            "scenario": "stress",
            "value": "20",
            "source": {"sheet": "Баланс", "cell": "J40"},
        }
    )
    query = f"Покажи {LABEL} за 2023–2027" + (" в базовом сценарии" if selected else "")
    row = {"sheet": "Баланс", "label": LABEL, "scenario": "base"}
    payload = {"rows": [row], "periods": YEARS}
    if with_task:
        payload["task"] = [{**row, "periods": YEARS, "quote": query}]
    results = []
    model = Gateway([action(wire, "read_table", payload, "table"), finish(wire, results)])
    answer = await send(application(parser, model, MemorySaver(), wire), query, "test")
    assert answer["satisfactory"] is selected
    assert results[0]["status"] == ("ok" if selected else "partial")
    assert ("F12" in {c["cell"] for c in answer["citations"]}) is selected


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_saved_scope_redis_restart_when_opted_in(wire):
    import os
    from uuid import uuid4

    from langgraph.checkpoint.redis.aio import AsyncRedisSaver

    url = os.getenv("FCA_V2_TEST_REDIS")
    if not url:
        pytest.skip("set FCA_V2_TEST_REDIS to disposable Redis with Search + JSON")
    thread, parser, results = uuid4().hex, Annual(reverse=True), []
    done = finish(wire, results)
    async with AsyncRedisSaver.from_conn_string(url) as saver:
        await saver.asetup()
        model = Gateway([*read(wire), done, reduce(wire, "min", exclude=True), done])
        app = application(parser, model, saver, wire)
        await send(app, OPEN, "open", thread=thread)
        low = await send(app, LOW, "min", thread=thread)
        assert low["satisfactory"]
    async with AsyncRedisSaver.from_conn_string(url) as saver:
        await saver.asetup()
        model = Gateway([reduce(wire, "max"), done, reduce(wire, "min", parent=True), done])
        app = application(parser, model, saver, wire, "refs")
        replay = await send(app, LOW, "min", thread=thread)
        assert replay["citations"] == low["citations"] and not model.history
        for q, key, value in [(HIGH, "max", "110000000"), (UNDO, "restore", "65000000")]:
            assert (await send(app, q, key, thread=thread))["satisfactory"]
            assert results[-1]["data"]["value"] == value
    assert parser.lookups == 1
