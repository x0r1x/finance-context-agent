"""Exercise the real public graph, with a deterministic, scope-sensitive semantic judge."""

import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.app import create_app
from finance_context_agent.clients.registry import MemoryBookRegistry
from finance_context_agent.settings import Settings
from finance_context_agent.v2.graph import build_v2_graph
from finance_context_agent.v2.runtime import Arguments, ToolRegistry
from tests.test_v2_engine import Legacy, Lock, chat, fn


class Row(Arguments):
    name: str
    period: str


FIRST = "Покажи доход, затем резерв."
FOLLOW = "А для второй строки за предыдущий квартал?"
SECOND = "Покажи доход. И сопоставь с планом."


def envelope(name, args):
    return fn(name, args, uuid4().hex)


def create(gateway, n=6):
    settings = Settings(
        agent_engine="v2", v2_tool_mode="native", auth_disabled=True, v2_model_calls=n
    )
    registry = MemoryBookRegistry({"local:local": ["a"]})
    tools = ToolRegistry()

    async def read(name, args, context):
        row, period = args["name"], args["period"]
        item = {
            "text": f"{row}/{period}",
            "citations": [
                {
                    "job_id": "a",
                    "sheet": "Расходы",
                    "cell": "A7",
                    "row_key": row,
                    "label_path": ["Узел", row],
                    "period_id": period,
                    "value": "41",
                }
            ],
        }
        return {"status": "ok", "facts": [item], "data": {}}

    tools.register({"read_test_row": (Row, "Read exactly one synthetic row and period.")}, read)
    graph = build_v2_graph(
        SimpleNamespace(), gateway, MemorySaver(), settings, registry=registry, tools=tools
    )
    return create_app(settings, graph=Legacy(), v2_graph=graph, registry=registry, lock=Lock())


def tool_results(messages):
    return [
        json.loads(m["content"])
        for m in messages
        if m["role"] == "tool" and "fact_refs" in m["content"]
    ]


class ScopeJudge:
    def __init__(self, mode):
        self.mode = mode
        self.verdicts = []
        self.calls = []
        self.terminal = []

    async def complete(self, *, messages, tools=None):
        data = json.loads(messages[1]["content"])
        verify = tools[0]["function"]["name"] == "verify_answer"
        self.calls.append("verify" if verify else "plan")
        if verify:
            parts = data["parts"]
            q = data["user_question"]
            decision = "supported"
            if q == FIRST:
                assert [p["evidence"][0]["sources"][0]["row_key"] for p in parts] == [
                    "Доход",
                    "Резерв",
                ]
            elif q == FOLLOW:
                earlier = data["previous_verified_results"][-1]["ordered"]
                prev = earlier[1]["sources"][0]
                assert prev["label_path"] == ["Узел", "Резерв"] and prev["period_id"] == "2026Q4"
                cur = parts[0]["evidence"][0]["sources"][0]
                if cur["row_key"] != prev["row_key"] or cur["period_id"] != "2026Q3":
                    decision = "different_scope"
            elif q == SECOND:
                if len(parts) != 2 or not parts[1]["missing"] or parts[1]["evidence"]:
                    decision = "missing_part"
                assert parts[0]["evidence"][0]["sources"][0]["row_key"] == "Доход"
            else:
                raise AssertionError(q)
            self.verdicts.append(decision)
            return envelope(
                "verify_answer",
                {
                    "decision": decision,
                    "supported_parts": [0]
                    if self.mode == "verified-part" and decision == "missing_part"
                    else [],
                },
            )
        q = data["question"]
        res = tool_results(messages)
        last = messages[-1]["content"] or ""
        if q == FIRST:
            if len(res) < 2:
                # Collect in the opposite order: the ordinal in memory must come from the answer.
                return envelope(
                    "read_test_row", {"name": ["Резерв", "Доход"][len(res)], "period": "2026Q4"}
                )
            return envelope(
                "finish",
                {
                    "parts": [
                        {"quote": "Покажи доход,", "refs": res[1]["fact_refs"]},
                        {"quote": "затем резерв.", "refs": res[0]["fact_refs"]},
                    ]
                },
            )
        if q == FOLLOW:
            if not res:
                return envelope(
                    "read_test_row",
                    {
                        "name": "Доход" if self.mode == "wrong-row" else "Резерв",
                        "period": "2026Q4" if self.mode == "wrong-quarter" else "2026Q3",
                    },
                )
            return envelope("finish", {"parts": [{"quote": q, "refs": res[0]["fact_refs"]}]})
        assert q == SECOND
        if "finalize_with_available_evidence" not in last:
            return envelope(
                "read_test_row",
                {"name": "Доход" if not res else "Соседняя строка", "period": "2026Q1"},
            )
        self.terminal.append([spec["function"]["name"] for spec in tools])
        return envelope(
            "finish",
            {
                "parts": [
                    {"quote": "Покажи доход.", "refs": res[0]["fact_refs"]},
                    {
                        "quote": "И сопоставь с планом.",
                        "refs": res[1]["fact_refs"]
                        if self.mode in ("wrong-complete", "verified-part")
                        else [],
                        "missing": self.mode == "partial",
                    },
                ]
            },
        )


@pytest.mark.parametrize("mode", ["correct", "wrong-row", "wrong-quarter"])
async def test_elliptical_ref_only_matches_server_displayed_second_row_previous_period(mode):
    llm = ScopeJudge(mode)
    app = create(llm)
    assert (await chat(app, FIRST, job="a")).json()["satisfactory"]
    result = (await chat(app, FOLLOW, job="a")).json()
    assert result["satisfactory"] == (mode == "correct")
    if mode == "correct":
        assert "Резерв/2026Q3" in result["choices"][0]["message"]["content"]
    else:
        assert llm.verdicts[-1] == "different_scope" and not result["citations"]


@pytest.mark.parametrize("mode", ["partial", "wrong-complete", "verified-part"])
async def test_final_two_calls_are_reserved_and_never_emit_unrelated_facts(mode):
    llm = ScopeJudge(mode)
    result = (await chat(create(llm, 4), SECOND, job="a")).json()
    text = result["choices"][0]["message"]["content"]
    assert llm.terminal == [["finish"]] and len(llm.calls) == 4 and llm.calls[-1] == "verify"
    assert not result["satisfactory"] and "Соседняя строка" not in text
    if mode in ("partial", "verified-part"):
        assert "Доход/2026Q1" in text and "И сопоставь с планом." in text
    else:
        assert llm.verdicts == ["missing_part"] and not result["citations"]


@pytest.mark.parametrize("continuation", ["Резерв", "Отмени это. Вместо этого покажи налог."])
async def test_latest_user_turn_authoritative_after_clarification_includes_actual_question(
    continuation,
):
    before = "Какая строка изменилась?"
    ask = "Доход или резерв?"
    expected = "Резерв" if continuation == "Резерв" else "Налог"

    class ClarificationJudge:
        def __init__(self):
            self.witnesses = []

        async def complete(self, *, messages, tools=None):
            data = json.loads(messages[1]["content"])
            if tools[0]["function"]["name"] == "verify_answer":
                self.witnesses.append(data)
                ok = (
                    data["user_question"] == continuation
                    and data["parts"][0]["question_fragment"] == continuation
                    and data["preceding_clarification_exchange"]["question"] == before
                    and data["preceding_clarification_exchange"]["clarifying_question"] == ask
                    and data["parts"][0]["evidence"][0]["sources"][0]["row_key"] == expected
                )
                return envelope(
                    "verify_answer", {"decision": "supported" if ok else "different_scope"}
                )
            q = data["question"]
            res = tool_results(messages)
            if q == before:
                if not res:
                    return envelope("read_test_row", {"name": "Лишнее", "period": "2022Q1"})
                return envelope("clarify", {"question": ask})
            assert (
                q == continuation
                and data["preceding_clarification_exchange"]["clarifying_question"] == ask
            )
            if not res:
                return envelope("read_test_row", {"name": expected, "period": "2026Q1"})
            return envelope("finish", {"parts": [{"quote": q, "refs": res[0]["fact_refs"]}]})

    model = ClarificationJudge()
    app = create(model, 4)
    first = (await chat(app, before, job="a")).json()
    assert first["awaiting_user"]
    second = (await chat(app, continuation, job="a")).json()
    assert second["satisfactory"] and len(model.witnesses) == 1
    assert expected + "/2026Q1" in second["choices"][0]["message"]["content"]
    assert "Лишнее" not in second["choices"][0]["message"]["content"]


@pytest.mark.parametrize(
    ("name", "marker", "unmet", "complete"),
    [
        ("read_table", False, False, True),
        ("compute_batch", False, False, True),
        ("read_table", False, True, False),
        ("read_table", None, False, False),
        ("other_unproven", False, False, False),
    ],
)
async def test_trusted_per_fact_completeness_does_not_mask_required_gap(
    name, marker, unmet, complete
):
    q = "Прочти поступления."
    missing = " И вторую строку."

    class Judge:
        async def complete(self, *, messages, tools=None):
            if tools[0]["function"]["name"] == "verify_answer":
                body = json.loads(messages[1]["content"])
                parts = body["parts"]
                ok = (
                    parts[0]["question_fragment"] == q
                    and parts[0]["evidence"][0]["sources"][0]["cell"] == "N45"
                )
                ok &= not unmet or (
                    len(parts) == 2 and parts[1]["missing"] and not parts[1]["evidence"]
                )
                return envelope(
                    "verify_answer", {"decision": "supported" if ok else "missing_part"}
                )
            results = tool_results(messages)
            if not results:
                return envelope(name, {})
            parts = [{"quote": q, "refs": results[0]["fact_refs"]}]
            if unmet:
                parts.append({"quote": missing.strip(), "missing": True})
            return envelope("finish", {"parts": parts})

    from finance_context_agent.v2.runtime import Empty

    registry = MemoryBookRegistry({"local:local": ["a"]})
    settings = Settings(agent_engine="v2", v2_tool_mode="native", auth_disabled=True)
    tools = ToolRegistry()

    async def handler(_name, args, ctx):
        fact = {"text": "Движение: 47", "citations": [{"cell": "N45", "sheet": "План"}]}
        if marker is not None:
            fact["partial"] = marker
        return {
            "data": {},
            "status": "partial",
            "facts": [fact],
            "missing": ["sibling_row_unavailable"],
        }

    tools.register({name: (Empty, "Synthetic isolated piece of evidence")}, handler)
    graph = build_v2_graph(
        SimpleNamespace(), Judge(), MemorySaver(), settings, registry=registry, tools=tools
    )
    app = create_app(settings, graph=Legacy(), v2_graph=graph, registry=registry, lock=Lock())
    result = (await chat(app, q + (missing if unmet else ""), job="a")).json()
    assert (
        result["satisfactory"] is complete
        and "Движение: 47" in result["choices"][0]["message"]["content"]
    )
    if unmet:
        assert "v2:part_unconfirmed" in result["gaps"]
