"""Whitelisted model calls and deterministic answer assembly."""

from __future__ import annotations

import json
import math
from collections.abc import Collection
from typing import Any

from finance_context_agent.clients.llm import OpenAIChat
from finance_context_agent.v2.runtime import Finish, canonical


def _unique(pairs: list[tuple[str, Any]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate_json_key")
    return obj


def _finite(text: str) -> float:
    number = float(text)
    if not math.isfinite(number):
        raise ValueError("nonfinite_number")
    return number


def _object(raw: str | bytes) -> dict:
    try:
        obj = json.loads(
            raw, object_pairs_hook=_unique, parse_constant=_finite, parse_float=_finite
        )
    except RecursionError as exc:
        raise ValueError("json_too_deep") from exc
    if not isinstance(obj, dict):
        raise ValueError("expected_object")
    return obj


async def complete(model, *, messages: list[dict], tools: list[dict] | None = None) -> dict:
    """Read the original message before legacy decoding can discard keys or invent IDs."""
    if not isinstance(model, OpenAIChat):
        # In-process models already return the normalized call format.
        return await model.complete(messages=messages, tools=tools)
    response = await model.completion_response(messages=messages, tools=tools)
    choices = _object(response.content).get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ValueError("expected_one_choice")
    choice = choices[0]
    message = choice.get("message")
    if choice.get("finish_reason") in ("length", "content_filter") or not isinstance(message, dict):
        raise ValueError("incomplete_message")
    if message.get("role", "assistant") != "assistant" or message.get("refusal"):
        raise ValueError("unexpected_message")
    if tools and not _single_call(message).get("function"):
        raise ValueError("expected_function")
    return message


def _single_call(response: dict) -> dict:
    calls = response.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        raise ValueError("expected_one_tool")
    return calls[0]


def _call_id(call: dict) -> str:
    call_id = call.get("id")
    if not isinstance(call_id, str) or len(call_id) > 200 or not call_id.strip():
        raise ValueError("invalid_call_id")
    call_id.encode()
    return call_id


def proposed_ids(response: dict) -> list[str]:
    """Reserve a native ID even when its arguments fail validation on this turn."""
    if not isinstance(response, dict) or not response.get("tool_calls"):
        return []
    return [_call_id(_single_call(response))]


def _native(response: dict) -> tuple[str, str, dict]:
    call = _single_call(response)
    call_id = _call_id(call)
    if response.get("content") not in (None, "") or call.get("error") is not None:
        raise ValueError("ambiguous_tool_call")
    if "function" in call:
        fn = call["function"]
        if (
            call.get("type") != "function"
            or "name" in call
            or "arguments" in call
            or not isinstance(fn, dict)
        ):
            raise ValueError("expected_function")
        args = fn.get("arguments")
        return call_id, fn.get("name"), _object(args) if isinstance(args, str) else args

    # A normalized adapter may also provide the original argument string.
    args = call.get("arguments")
    if "raw" in call and canonical(_object(call["raw"])) != canonical(args):
        raise ValueError("inconsistent_arguments")
    return call_id, call.get("name"), args


def decode(response: dict, mode: str, seq: int, *, seen_ids: Collection[str] = ()) -> dict:
    if not isinstance(response, dict) or response.get("function_call") is not None:
        raise ValueError("unexpected_message")
    if mode == "native":
        call_id, name, args = _native(response)
        if call_id in seen_ids:
            raise ValueError("repeated_call_id")
    elif mode == "json":
        content = response.get("content")
        if response.get("tool_calls") not in (None, []) or not isinstance(content, str):
            raise ValueError("unexpected_wire_format")
        message = _object(content)
        if set(message) != {"name", "arguments"}:
            raise ValueError("expected_action_object")
        name, args, call_id = message["name"], message["arguments"], f"json-{seq}"
    else:
        raise ValueError("unexpected_wire_format")
    if not isinstance(name, str) or not name.strip() or not isinstance(args, dict):
        raise ValueError("invalid_action_shape")
    encoded = canonical(args)
    if len(name) > 80 or len(encoded) > 16000:
        raise ValueError("oversize_action")
    # Reject unpaired surrogates before writing messages or a checkpoint.
    name.encode()
    encoded.encode()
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
