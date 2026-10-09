"""One turn: the model talks and calls tools. Numbers are checked after."""

from __future__ import annotations

import json
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from finance_context_agent.citations import ground_reply
from finance_context_agent.clients.parser import ParserClient
from finance_context_agent.prompts import system_prompt
from finance_context_agent.settings import Settings
from finance_context_agent.tools import run_tool, tool_schemas


class AgentState(TypedDict, total=False):
    question: str
    job_id: str
    messages: list[dict[str, Any]]
    turn_messages: list[dict[str, Any]]
    pending_tools: list[dict[str, Any]]
    evidence: list[dict[str, Any]]
    calculations: list[dict[str, Any]]
    brief_values: list[str]
    draft: str
    citations: list[dict[str, Any]]
    gaps: list[str]
    satisfactory: bool
    steps: list[dict[str, Any]]


def build_graph(
    parser: ParserClient,
    model: Any,
    checkpointer: Any,
    settings: Settings | None = None,
) -> Any:
    settings = settings or Settings()

    async def model_node(state: dict[str, Any]) -> dict[str, Any]:
        messages = list(state.get("messages") or [])
        question = str(state.get("question") or "")
        turn = list(state.get("turn_messages") or [])
        if not turn:
            last = messages[-1] if messages else {}
            if last.get("role") != "user" or last.get("content") != question:
                messages = [*messages, {"role": "user", "content": question}]
        result = await model.complete(
            messages=[
                {"role": "system", "content": system_prompt()},
                *messages,
                *turn,
            ],
            tools=tool_schemas(),
        )
        calls = list(result.get("tool_calls") or [])
        if calls:
            turn.append(
                {
                    "role": "assistant",
                    "content": result.get("content") or "",
                    "tool_calls": [
                        {
                            "id": call["id"],
                            "type": "function",
                            "function": {
                                "name": call["name"],
                                "arguments": call.get("raw")
                                or json.dumps(call.get("arguments") or {}, ensure_ascii=False),
                            },
                        }
                        for call in calls
                    ],
                }
            )
            return {"messages": messages, "turn_messages": turn, "pending_tools": calls}
        text = str(result.get("content") or "")
        messages = [*messages, {"role": "assistant", "content": text}]
        return {
            "messages": messages,
            "turn_messages": [],
            "pending_tools": [],
            "draft": text,
        }

    async def tools_node(state: dict[str, Any]) -> dict[str, Any]:
        turn = list(state.get("turn_messages") or [])
        evidence = list(state.get("evidence") or [])
        calculations = list(state.get("calculations") or [])
        brief_values = list(state.get("brief_values") or [])
        steps = list(state.get("steps") or [])
        gaps = list(state.get("gaps") or [])
        job_id = str(state.get("job_id") or "")
        for call in state.get("pending_tools") or []:
            name = str(call.get("name") or "")
            if call.get("error"):
                result = {"error": call["error"]}
            else:
                outcome = await run_tool(
                    name,
                    call.get("arguments"),
                    parser=parser,
                    job_id=job_id,
                    evidence=evidence,
                    settings=settings,
                )
                result = outcome.get("result")
                if outcome.get("job_id"):
                    job_id = str(outcome["job_id"])
                evidence.extend(outcome.get("observations") or [])
                if outcome.get("calculation"):
                    calculations.append(outcome["calculation"])
                brief_values.extend(outcome.get("brief_values") or [])
            steps.append({"kind": "tool", "name": name})
            if isinstance(result, dict) and result.get("error") in (
                "report_not_ready",
                "not_found",
            ):
                gaps.append(str(result["error"]))
            turn.append(
                {
                    "role": "tool",
                    "tool_call_id": call.get("id") or "",
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
        return {
            "job_id": job_id,
            "turn_messages": turn,
            "pending_tools": [],
            "evidence": evidence,
            "calculations": calculations,
            "brief_values": brief_values,
            "steps": steps,
            "gaps": gaps,
        }

    async def check(state: dict[str, Any]) -> dict[str, Any]:
        grounded = ground_reply(
            question=str(state.get("question") or ""),
            text=str(state.get("draft") or ""),
            observations=list(state.get("evidence") or []),
            calculations=list(state.get("calculations") or []),
            brief_values=list(state.get("brief_values") or []),
        )
        steps = list(state.get("steps") or [])
        gaps = [*list(state.get("gaps") or []), *list(grounded["gaps"])]
        satisfactory = bool(grounded["satisfactory"]) and not state.get("gaps")
        steps.append({"kind": "verdict", "satisfactory": satisfactory, "gaps": gaps})
        return {
            "draft": grounded["draft"],
            "citations": grounded["citations"],
            "gaps": gaps,
            "satisfactory": satisfactory,
            "steps": steps,
            "turn_messages": [],
            "pending_tools": [],
        }

    def route_model(state: dict[str, Any]) -> str:
        if state.get("pending_tools"):
            return "tools"
        return "check"

    builder = StateGraph(AgentState)
    builder.add_node("model", model_node)
    builder.add_node("tools", tools_node)
    builder.add_node("check", check)
    builder.add_edge(START, "model")
    builder.add_conditional_edges("model", route_model, {"tools": "tools", "check": "check"})
    builder.add_edge("tools", "model")
    builder.add_edge("check", END)
    return builder.compile(checkpointer=checkpointer)
