"""One turn: the model talks and calls tools. Numbers are checked after."""

from __future__ import annotations

import json
import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from finance_context_agent.citations import ground_reply
from finance_context_agent.clients.parser import ParserClient
from finance_context_agent.prompts import (
    dialogue_state,
    summary_reminder,
    system_prompt,
    tool_reminder,
)
from finance_context_agent.scope import SCOPE_REPLY, needs_tool_reminder, outside
from finance_context_agent.settings import Settings
from finance_context_agent.text_numbers import NUMBER
from finance_context_agent.tools import run_tool, tool_schemas

_NUMBER_TOOLS = frozenset({"read_cells", "book_brief", "calculate"})
_TOOL_NAMES = frozenset(
    item["function"]["name"] for item in tool_schemas() if item.get("function")
)
_BARE_CALL = re.compile(
    r"^(?P<name>[A-Za-z_][A-Za-z0-9_]*)\s*(?:\(\s*\)|\{\s*\})$"
)
_OFFER = re.compile(r"\s*чем могу помочь[.!?…]*", re.IGNORECASE)
_SUMMARY_WORDS = ("саммари", "обзор", "пересказ")


class AgentState(TypedDict, total=False):
    question: str
    job_id: str
    book_name: str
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
    nudged: bool
    nudge_now: bool
    summary_nudged: bool
    outside: bool


def build_graph(
    parser: ParserClient,
    model: Any,
    checkpointer: Any,
    settings: Settings | None = None,
    *,
    topic: Any = None,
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
        prior_user, prior_answer = _previous_exchange(messages, question)
        if not turn and not state.get("nudged") and await outside(
            topic,
            question,
            str(state.get("book_name") or ""),
            prior_answer,
            margin=settings.topic_margin,
        ):
            messages = [*messages, {"role": "assistant", "content": SCOPE_REPLY}]
            return {
                "messages": messages,
                "turn_messages": [],
                "pending_tools": [],
                "draft": SCOPE_REPLY,
                "nudge_now": False,
                "outside": True,
            }
        result = await model.complete(
            messages=[
                {
                    "role": "system",
                    "content": system_prompt()
                    + " "
                    + dialogue_state(
                        book_name=str(state.get("book_name") or ""),
                        job_id=str(state.get("job_id") or ""),
                        prior_user=prior_user,
                        prior_answer=prior_answer,
                    ),
                },
                *messages,
                *turn,
            ],
            tools=tool_schemas(),
        )
        calls = list(result.get("tool_calls") or [])
        spoken = str(result.get("content") or "")
        if not calls:
            bare = _bare_tool(spoken, state.get("steps") or [])
            if bare == "":
                spoken = ""
            elif bare:
                calls = [
                    {
                        "id": "bare-0",
                        "name": bare,
                        "arguments": {},
                        "raw": "{}",
                    }
                ]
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
            return {
                "messages": messages,
                "turn_messages": turn,
                "pending_tools": calls,
                "nudge_now": False,
            }
        text = _drop_offer(spoken.strip())
        files = _listed_files(turn)
        if not text and files is not None:
            text = _file_line(files)
        elif not text and not turn and not state.get("nudged") and not state.get("steps"):
            return {
                "messages": messages,
                "turn_messages": [{"role": "user", "content": tool_reminder()}],
                "pending_tools": [],
                "nudged": True,
                "nudge_now": True,
            }
        elif not text:
            text = "Не удалось получить ответ."
        cell_tools = any(
            step.get("name") in _NUMBER_TOOLS for step in (state.get("steps") or [])
        )
        if (
            not turn
            and not state.get("nudged")
            and not state.get("steps")
            and (
                needs_tool_reminder(text, book_name=str(state.get("book_name") or ""))
                or (bool(NUMBER.findall(text)) and not cell_tools)
            )
        ):
            return {
                "messages": messages,
                "turn_messages": [{"role": "user", "content": tool_reminder()}],
                "pending_tools": [],
                "nudged": True,
                "nudge_now": True,
            }
        if _needs_summary(question, state):
            return {
                "messages": messages,
                "turn_messages": [*turn, {"role": "user", "content": summary_reminder()}],
                "pending_tools": [],
                "summary_nudged": True,
                "nudge_now": True,
            }
        messages = [*messages, {"role": "assistant", "content": text}]
        return {
            "messages": messages,
            "turn_messages": [],
            "pending_tools": [],
            "draft": text,
            "nudge_now": False,
        }

    async def tools_node(state: dict[str, Any]) -> dict[str, Any]:
        turn = list(state.get("turn_messages") or [])
        evidence = list(state.get("evidence") or [])
        calculations = list(state.get("calculations") or [])
        brief_values = list(state.get("brief_values") or [])
        steps = list(state.get("steps") or [])
        gaps = list(state.get("gaps") or [])
        job_id = str(state.get("job_id") or "")
        book_name = str(state.get("book_name") or "")
        for call in state.get("pending_tools") or []:
            name = str(call.get("name") or "")
            if call.get("error"):
                result: Any = {"error": call["error"]}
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
                if isinstance(result, dict) and outcome.get("job_id"):
                    filename = str(result.get("source_filename") or "")
                    if filename:
                        book_name = filename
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
            "book_name": book_name,
            "turn_messages": turn,
            "pending_tools": [],
            "evidence": evidence,
            "calculations": calculations,
            "brief_values": brief_values,
            "steps": steps,
            "gaps": gaps,
            "nudge_now": False,
        }

    async def check(state: dict[str, Any]) -> dict[str, Any]:
        question = str(state.get("question") or "")
        raw = _drop_offer(str(state.get("draft") or "").strip()) or "Не удалось получить ответ."
        steps = list(state.get("steps") or [])
        saw_numbers = any(step.get("name") in _NUMBER_TOOLS for step in steps)
        listed = any(step.get("name") == "list_books" for step in steps)
        bare_number = bool(NUMBER.findall(raw)) and not saw_numbers and not listed
        grounded = ground_reply(
            question=question,
            text=raw,
            observations=list(state.get("evidence") or []),
            calculations=list(state.get("calculations") or []),
            brief_values=list(state.get("brief_values") or []),
            enforce_numbers=saw_numbers or (bool(state.get("nudged")) and bare_number),
        )
        draft = str(grounded["draft"])
        citations = list(grounded["citations"])
        gaps = [*list(state.get("gaps") or []), *list(grounded["gaps"])]
        satisfactory = bool(grounded["satisfactory"]) and not state.get("gaps")
        if state.get("outside") and not saw_numbers and NUMBER.findall(draft):
            draft = SCOPE_REPLY
            citations = []
            gaps = [gap for gap in gaps if not str(gap).startswith("number:")]
            satisfactory = not state.get("gaps")
        steps.append({"kind": "verdict", "satisfactory": satisfactory, "gaps": gaps})
        messages = _publish(list(state.get("messages") or []), draft)
        return {
            "draft": draft,
            "citations": citations,
            "gaps": gaps,
            "satisfactory": satisfactory,
            "steps": steps,
            "messages": messages,
            "turn_messages": [],
            "pending_tools": [],
            "nudge_now": False,
        }

    def route_model(state: dict[str, Any]) -> str:
        if state.get("pending_tools"):
            return "tools"
        if state.get("nudge_now"):
            return "model"
        return "check"

    builder = StateGraph(AgentState)
    builder.add_node("model", model_node)
    builder.add_node("tools", tools_node)
    builder.add_node("check", check)
    builder.add_edge(START, "model")
    builder.add_conditional_edges(
        "model",
        route_model,
        {"tools": "tools", "model": "model", "check": "check"},
    )
    builder.add_edge("tools", "model")
    builder.add_edge("check", END)
    return builder.compile(checkpointer=checkpointer)


def _bare_tool(text: str, steps: list[dict[str, Any]]) -> str | None:
    """A registered name with empty braces, ``\"\"`` if that tool already ran, else None."""
    match = _BARE_CALL.fullmatch(text.strip())
    if not match:
        return None
    name = match.group("name")
    if name not in _TOOL_NAMES:
        return None
    if any(step.get("name") == name for step in steps):
        return ""
    return name


def _needs_summary(question: str, state: dict[str, Any]) -> bool:
    if state.get("summary_nudged"):
        return False
    folded = question.casefold()
    if not any(word in folded for word in _SUMMARY_WORDS):
        return False
    return not any(step.get("name") == "book_brief" for step in state.get("steps") or [])


def _drop_offer(text: str) -> str:
    return _OFFER.sub("", text).strip()


def _listed_files(turn: list[dict[str, Any]]) -> list[str] | None:
    found: list[str] | None = None
    for message in turn:
        if message.get("role") != "tool":
            continue
        raw = message.get("content")
        try:
            body = json.loads(raw) if isinstance(raw, str) else raw
        except json.JSONDecodeError:
            continue
        if not isinstance(body, dict) or "books" not in body:
            continue
        books = body.get("books")
        if not isinstance(books, list):
            continue
        found = []
        for item in books:
            if not isinstance(item, dict):
                continue
            name = str(item.get("source_filename") or "").strip()
            if name:
                found.append(name)
    return found


def _file_line(names: list[str]) -> str:
    if not names:
        return "Готовых книг нет."
    return ", ".join(names)


def _previous_exchange(messages: list[dict[str, Any]], question: str) -> tuple[str, str]:
    history = list(messages)
    if history and history[-1].get("role") == "user" and history[-1].get("content") == question:
        history = history[:-1]
    prior_user = ""
    prior_answer = ""
    for message in reversed(history):
        role = message.get("role")
        if role == "assistant" and not prior_answer:
            prior_answer = str(message.get("content") or "")
        elif role == "user" and prior_answer and not prior_user:
            prior_user = str(message.get("content") or "")
            break
    return prior_user, prior_answer


def _publish(messages: list[dict[str, Any]], draft: str) -> list[dict[str, Any]]:
    if messages and messages[-1].get("role") == "assistant":
        messages[-1] = {**messages[-1], "content": draft}
    return messages
