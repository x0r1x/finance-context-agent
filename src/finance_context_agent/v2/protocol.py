"""Whitelisted model calls and deterministic answer assembly."""

from __future__ import annotations

import json
from typing import Any

from finance_context_agent.v2.runtime import Finish, canonical


def decode(response: dict, mode: str, seq: int) -> dict:
    if mode == "native":
        calls = response.get("tool_calls") or []
        if len(calls) != 1:
            raise ValueError("expected_one_tool")
        call = calls[0]
        if call.get("error"):
            raise ValueError("invalid_tool_arguments")
        call_id, name, args = call.get("id"), call.get("name"), call.get("arguments")
    else:
        if response.get("tool_calls"):
            raise ValueError("unexpected_wire_format")
        message = json.loads(response.get("content") or "")
        if not isinstance(message, dict) or set(message) != {"name", "arguments"}:
            raise ValueError("expected_action_object")
        name, args, call_id = message["name"], message["arguments"], f"json-{seq}"
    if not isinstance(name, str) or not isinstance(args, dict) or not isinstance(call_id, str):
        raise ValueError("invalid_action_shape")
    if not 0 < len(call_id) <= 200 or len(name) > 80 or len(canonical(args)) > 16000:
        raise ValueError("oversize_action")
    return {"id": call_id, "name": name, "args": args}


def exchange(call: dict, result: dict, mode: str) -> list[dict]:
    """Only trusted adapter data is returned. Native responses keep the matching call ID."""
    if mode == "native":
        return [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {"name": call["name"], "arguments": canonical(call["args"])},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": call["id"], "content": canonical(result)},
        ]
    return [
        {
            "role": "assistant",
            "content": canonical({"name": call["name"], "arguments": call["args"]}),
        },
        {"role": "user", "content": canonical(result)},
    ]


def render(parts: Finish, question: str, facts: dict) -> dict[str, Any]:
    word = lambda s: "".join(s.split()).casefold()  # noqa: E731
    if "".join(word(p.quote) for p in parts.parts) != word(question):
        raise ValueError("uncovered_question")
    selected, used, gaps = [], set(), []
    for part in parts.parts:
        if not part.refs and not part.missing:
            raise ValueError("part_without_evidence")
        for ref in part.refs:
            if ref not in facts:
                raise ValueError("unknown_evidence")
            if ref not in used:
                selected.append(facts[ref])
                used.add(ref)
        if part.missing:
            gaps.append("v2:part_unconfirmed")
    result = finish_output(selected, gaps)
    for part in parts.parts:
        if part.missing:
            result["draft"] += "\nНе подтверждено по запросу: «" + part.quote + "»"
    return result


def finish_output(selected: list, gaps: list) -> dict:
    lines, citations = [], []
    for fact in selected:
        lines.append(fact["text"])
        citations.extend(fact.get("citations") or [])
        if fact.get("partial"):
            gaps.append("v2:partial_source")
    if gaps:
        lines.append("Часть запроса не подтверждена данными книги.")
    if not lines:
        lines.append("Не удалось подтвердить ответ по данным книги.")
    return {
        "draft": "\n".join(lines),
        "citations": citations,
        "satisfactory": bool(selected) and not gaps,
        "gaps": list(dict.fromkeys(gaps)),
    }
