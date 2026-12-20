"""Validate the original model wire format before normalization can hide ambiguity."""

import json

import httpx
import pytest

from finance_context_agent.clients.llm import OpenAIChat
from finance_context_agent.v2.protocol import complete, decode, exchange, proposed_ids
from finance_context_agent.v2.runtime import Finish
from finance_context_agent.v2.verify import check_meaning


def native_call(**fields):
    return {
        "type": "function",
        "function": {"name": "find_rows", "arguments": '{"query":"Долг"}'},
        **fields,
    }


def envelope(message):
    return json.dumps({"choices": [{"message": message}]})


def client_for(raw):
    return httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, text=raw)))


async def read(raw, mode="native"):
    async with client_for(raw) as client:
        model = OpenAIChat("https://gateway.invalid", "", "synthetic", client=client)
        message = await complete(model, messages=[], tools=[{}] if mode == "native" else None)
        return decode(message, mode, 1)


@pytest.mark.parametrize("mode", ["native", "json"])
@pytest.mark.parametrize(
    "argument",
    [
        r'{"parts":[{"sheet":"План","sh\u0065et":"Факт"}]}',
        '{"values":[NaN]}',
        '{"values":[Infinity]}',
        '{"values":[-Infinity]}',
        '{"values":[1e999]}',
        r'{"query":"\ud800"}',
        "null",
        "[]",
        "{} {}",
    ],
)
async def test_reject_invalid_arguments_in_both_formats(mode, argument):
    if mode == "native":
        call = native_call(id="x")
        call["function"]["arguments"] = argument
        message = {"tool_calls": [call]}
    else:
        message = {"content": '{"name":"find_rows","arguments":' + argument + "}"}
    with pytest.raises(ValueError):
        await read(envelope(message), mode)


@pytest.mark.parametrize(
    "change",
    [
        ('"choices":', '"choices":[],"choices":'),
        ('"message":', '"message":{},"message":'),
        ('"tool_calls":', '"tool_calls":[],"tool_calls":'),
        ('"id":', '"id":"other","id":'),
        ('"function":', '"function":{},"function":'),
        ('"arguments":', '"arguments":{},"arguments":'),
        ('"arguments":', '"other":[{"a":1,"a":2}],"arguments":'),
        ('"arguments":', '"other":1e999,"arguments":'),
        ('"message":', '"finish_reason":"length","message":'),
    ],
)
async def test_outer_response_checked_before_fields_can_disappear(change):
    raw = envelope({"tool_calls": [native_call(id="x")]})
    with pytest.raises(ValueError):
        await read(raw.replace(*change))


async def test_invalid_outer_envelope_reserves_both_duplicate_ids_but_cannot_dispatch():
    body = envelope({"tool_calls": [native_call(id="second")]})
    raw = body.replace('"id":', '"id":"first","id":')
    async with client_for(raw) as client:
        model = OpenAIChat("https://gateway.invalid", "", "synthetic", client=client)
        rejected = await complete(model, messages=[], tools=[{}])
    assert proposed_ids(rejected) == ["first", "second"]
    with pytest.raises(ValueError):
        decode(rejected, "native", 1)


@pytest.mark.parametrize("mode", ["native", "json"])
async def test_cannot_choose_one_of_several_completions(mode):
    message = (
        {"tool_calls": [native_call(id="x")]}
        if mode == "native"
        else {"content": '{"name":"list_books","arguments":{}}'}
    )
    raw = json.dumps({"choices": [{"message": message}, {"message": {}}]})
    with pytest.raises(ValueError, match="expected_one_choice"):
        await read(raw, mode)


@pytest.mark.parametrize("mode", ["native", "json"])
@pytest.mark.parametrize("reason", ["tool_calls", "stop", "error", [], None, "length"])
async def test_finish_reason_must_confirm_the_selected_protocol(mode, reason):
    native = mode == "native"
    message = (
        {"tool_calls": [native_call(id="x")]}
        if native
        else {"content": '{"name":"find_rows","arguments":{"query":"Долг"}}'}
    )
    raw = json.dumps({"choices": [{"message": message, "finish_reason": reason}]})
    if reason == ("tool_calls" if native else "stop"):
        assert (await read(raw, mode))["name"] == "find_rows"
    else:
        with pytest.raises(ValueError, match="incomplete_message"):
            await read(raw, mode)


def test_rejected_response_reserves_valid_ids_across_choices_with_bounded_storage():
    messages = [{"tool_calls": [None, native_call(id=uid)]} for uid in ("a", "", "b", "a")]
    assert proposed_ids({"choices": [{"message": m} for m in messages]}) == ["a", "b"]
    many = [native_call(id=str(i)) for i in range(100)]
    ids = proposed_ids({"tool_calls": many})
    assert len(ids) <= 32
    with pytest.raises(ValueError):
        decode({"tool_calls": [many[-1]]}, "native", 2, seen_ids=ids)


@pytest.mark.parametrize(
    "fields", [{}, *({"id": v} for v in (None, "", " \t", 1, True, "x" * 201))]
)
async def test_id_cannot_be_invented_or_coerced(fields):
    with pytest.raises(ValueError, match="invalid_call_id"):
        await read(envelope({"tool_calls": [native_call(**fields)]}))


@pytest.mark.parametrize(
    "message",
    [
        {"tool_calls": [native_call(id="x"), None]},
        {"tool_calls": [native_call(id="x"), native_call(id="y")]},
        {"tool_calls": [native_call(id="x", name="read_series")]},
        {"tool_calls": [native_call(id="x", arguments={})]},
        {"tool_calls": [native_call(id="x", type="custom")]},
        {"tool_calls": [native_call(id="x", function={"name": "list_books"})]},
        {"tool_calls": [native_call(id="x")], "function_call": {"name": "read_series"}},
        {"tool_calls": [native_call(id="x")], "content": '{"name":"read_series","arguments":{}}'},
        {"tool_calls": [{"id": "x", "name": "read_series", "arguments": {}}]},
    ],
)
async def test_no_ambiguous_or_partial_native_action(message):
    with pytest.raises(ValueError):
        await read(envelope(message))


async def test_legacy_keeps_its_generated_ids_and_argument_handling():
    call = native_call(function={"name": "find_rows", "arguments": '{"a":1,"a":2}'})
    async with client_for(envelope({"tool_calls": [call]})) as client:
        model = OpenAIChat("https://gateway.invalid", "", "synthetic", client=client)
        result = await model.complete(messages=[], tools=[{}])
        (normalized,) = result["tool_calls"]
        assert normalized["id"] == "call-0" and normalized["arguments"] == {"a": 2}
        with pytest.raises(ValueError, match="duplicate_json_key"):
            decode(result, "native", 1)


async def test_native_id_round_trip_and_per_turn_uniqueness():
    message = {"tool_calls": [native_call(id="a")]}
    call = await read(envelope(message))
    assert call == {"id": "a", "name": "find_rows", "args": {"query": "Долг"}}
    proposal, result = exchange(call, {"status": "ok"}, "native")
    assert proposal["tool_calls"][0]["id"] == result["tool_call_id"] == "a"
    with pytest.raises(ValueError, match="repeated_call_id"):
        decode(message, "native", 3, seen_ids=[*proposed_ids(message), "b"])
    assert decode(message, "native", 1, seen_ids=[]) == call
    action = json.dumps({"name": call["name"], "arguments": call["args"]})
    text = {"content": action, "tool_calls": []}
    assert proposed_ids(text) == []
    assert await read(envelope(text), "json") == {**call, "id": "json-1"}


@pytest.mark.parametrize(
    ("uid", "arguments", "fault"),
    [
        ("search", '{"decision":"supported"}', "repeated_call_id"),
        ("judge", '{"decision":"missing_part","decision":"supported"}', "duplicate_json_key"),
    ],
)
async def test_verifier_cannot_override_a_veto_or_reuse_an_agent_id(uid, arguments, fault):
    fn = {"name": "verify_answer", "arguments": arguments}
    message = {"tool_calls": [native_call(id=uid, function=fn)]}
    parts = Finish.model_validate({"parts": [{"quote": "Debt", "refs": ["r"]}]})
    ids = ["search", "finish"]
    async with client_for(envelope(message)) as client:
        model = OpenAIChat("https://gateway.invalid", "", "synthetic", client=client)
        with pytest.raises(ValueError, match=fault):
            await check_meaning(
                model, "native", "Debt", "", parts, {"r": {"text": "Debt: 1"}}, 3, seen_ids=ids
            )
    assert uid in ids


@pytest.mark.parametrize("reason", ["length", "error", []])
async def test_incomplete_verdict_reserves_its_id_before_repair(reason):
    fn = {"name": "verify_answer", "arguments": '{"decision":"supported"}'}
    message = {"tool_calls": [native_call(id="judge", function=fn)]}
    raw = json.dumps({"choices": [{"message": message, "finish_reason": reason}]})
    parts = Finish.model_validate({"parts": [{"quote": "Debt", "refs": ["r"]}]})
    ids = ["finish"]
    async with client_for(raw) as client:
        model = OpenAIChat("https://gateway.invalid", "", "synthetic", client=client)
        with pytest.raises(ValueError, match="incomplete_message"):
            await check_meaning(
                model, "native", "Debt", "", parts, {"r": {"text": "Debt: 1"}}, 2, seen_ids=ids
            )
    assert ids == ["finish", "judge"]
