"""Repairs use the same server schema, call IDs, and budgets in both transports."""

import pytest
from langgraph.checkpoint.memory import MemorySaver
from pydantic import ValidationError

from finance_context_agent.v2.argument_hints import argument_hint
from finance_context_agent.v2.runtime import canonical, configured_tools
from tests.test_v2_engine import Gateway
from tests.test_v2_scope_dialogue import (
    LOW,
    OPEN,
    YEARS,
    Annual,
    application,
    finish,
    focus,
    previous,
    read,
    reduce,
    send,
)
from tests.test_v2_task_scope import action


def hint(name, args):
    tools = configured_tools(scoped=True)
    with pytest.raises(ValidationError) as error:
        tools.specs[name][0].model_validate(args, strict=True)
    return argument_hint(name, args, tools.schemas(), error.value)


P = "p_" + 24 * "a"
BASE = {"scope": "s_" + 24 * "c", "expr": {"max": "r_" + 24 * "b"}}
COUNT = {"by": "year", "from": "selection", "last": P}


@pytest.mark.parametrize(
    "rule,path,reason,expected",
    [
        ({"last": COUNT}, ".last", "string_type", "parameters"),
        ({"periods": "private"}, ".periods", "string_pattern_mismatch", "parameters"),
        ({**COUNT, "where": {"phase": "private"}}, ".where.phase", "literal_error", "forecast"),
        ({**COUNT, "from": False}, ".from", "literal_error", "calendar"),
        ({"by": "month", "first": P}, ".from", "missing", "selection"),
        ({"first": P, "last": P}, "", "one_of", "last"),
    ],
)
def test_compute_reports_wire_path_for_selected_variant(rule, path, reason, expected):
    args = {**BASE, "select": [{"exclude": {"phase": "actual"}}, {"keep": rule}]}
    out = hint("compute", args)
    assert (out["path"], out["reason"]) == ("select[1].keep" + path, reason)
    assert expected in out["expected"]
    assert "private" not in canonical(out) and P not in canonical(out)


@pytest.mark.parametrize(
    "name,args,path,expected",
    [
        (
            "find_rows",
            {"query": "x", "task": [{"quote": OPEN, "currency": "USD"}]},
            "task[0].currency",
            "read_series.currency",
        ),
        ("read_table", {"row_ref": "private"}, "rows", "sheet"),
        ("read_series", {"row_ref": "private"}, "periods", "array"),
        (
            "read_series",
            {"periods": YEARS, "row_ref": "r", "task": {"quote": OPEN}},
            "task",
            "array",
        ),
        (
            "compute",
            {**BASE, "expr": {"sub": ["obs_" + "e" * 24, "private"]}},
            "expr.sub[1]",
            "obs_",
        ),
        ("compute", {**BASE, "expr": {"max": [], "min": []}}, "expr", "max"),
    ],
)
def test_hint_contains_schema_fields_only(name, args, path, expected):
    out = hint(name, args)
    assert out["path"] == path and expected in out["expected"]
    assert not any(text in canonical(out) for text in ("USD", OPEN, "private"))


def test_unfamiliar_schema_keeps_plain_rejection():
    tools = configured_tools(scoped=True)
    args = {**BASE, "expr": {"max": False}}
    with pytest.raises(ValidationError) as error:
        tools.specs["compute"][0].model_validate(args, strict=True)
    specs = tools.schemas()
    schema = next(s["function"]["parameters"] for s in specs if s["function"]["name"] == "compute")
    del schema["$defs"]["Maximum"]
    assert argument_hint("compute", args, specs, error.value) == {}


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_scope_repairs_require_a_new_valid_proposal(wire):
    parser, results = Annual(reverse=True), []
    done = finish(wire, results)
    search, series = read(wire)

    def misplaced_quote(messages):
        row = previous(messages)["data"]["rows"][0]
        args = {"row_ref": row["ref"], "periods": YEARS, "quote": OPEN}
        return action(wire, "read_series", args, "bad-read")

    def corrected_read(messages):
        assert parser.lookups == 0
        hint = previous(messages)
        assert hint["status"] == "invalid" and hint["code"] == "arguments_do_not_match_schema"
        assert (hint["tool"], hint["path"], hint["reason"]) == (
            "read_series",
            "quote",
            "extra_forbidden",
        )
        assert "task[].quote" in hint["expected"] and OPEN not in hint["expected"]
        if wire == "native":
            assert messages[-1]["tool_call_id"] == "bad-read"
        return series(messages[:-2])

    def nested_count(messages):
        current = focus(messages)
        [ref] = current["scopes"]
        [param] = current["parameters"]
        rule = {"first": param, "where": {"phase": "forecast"}, "by": "year", "from": "calendar"}
        args = {
            "scope": ref["scope_ref"],
            "expr": {"min": ref["series_ref"]},
            "select": [{"exclude": {"first": rule}}],
        }
        return action(wire, "compute", args, "bad-count")

    def corrected_count(messages):
        hint = previous(messages)
        assert (hint["tool"], hint["path"], hint["reason"]) == (
            "compute",
            "select[0].exclude.first",
            "string_type",
        )
        assert all(
            k in hint["expected"]
            for k in (
                'select[0].exclude {"first":"<parameter_ref>"',
                "parameters",
                "by",
                "from",
                "where",
            )
        )
        if wire == "native":
            assert messages[-1]["tool_call_id"] == "bad-count"
        return reduce(wire, "min", exclude=True)(messages)

    gateway = Gateway(
        [search, misplaced_quote, corrected_read, done, nested_count, corrected_count, done]
    )
    app = application(parser, gateway, MemorySaver(), wire)
    assert (await send(app, OPEN, "read"))["satisfactory"]
    answer = await send(app, LOW, "filter")
    assert answer["satisfactory"] and parser.lookups == 1
    assert results[1]["data"]["value"] == "90000000"
    assert {(c["cell"], c["period_id"]) for c in answer["citations"]} == {
        (parser.cells[period], period) for period in ("2023", "2026", "2027")
    }


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("question", ["Без 2024 года какой минимум?", "Exclude 2024. Minimum?"])
async def test_unknown_parameter_and_wrong_action_need_different_repairs(wire, question):
    results = []
    done = finish(wire, results)

    def propose(attempt):
        def step(messages):
            current = focus(messages)
            [ref] = current["scopes"]
            [key] = current["parameters"]
            typo = key[:-1] + ("1" if key[-1] == "0" else "0")
            if attempt:
                error = previous(messages)
                assert error["status"] == "invalid" and not error["fact_refs"]
                [why] = error["missing"]
                assert key not in why and typo not in why
                if attempt == 1:
                    assert "select[0].exclude.periods: неизвестная ссылка" in why
                else:
                    assert "select[0].keep.periods: действие не совпадает" in why
            operation = "keep" if attempt == 1 else "exclude"
            args = {
                "scope": ref["scope_ref"],
                "expr": {"min": ref["series_ref"]},
                "select": [{operation: {"periods": key if attempt else typo}}],
            }
            return action(wire, "compute", args, f"select-{attempt}")

        return step

    gateway = Gateway([*read(wire), done, propose(0), propose(1), propose(2), done])
    app = application(Annual(reverse=True), gateway, MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    answer = await send(app, question, "repair")
    assert answer["satisfactory"]
    assert {c["period_id"] for c in answer["citations"]} == set(YEARS) - {"2024"}


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("profile", ["scope", "refs"])
async def test_repeated_errors_do_not_expand_repair_limit_or_echo_unknown_keys(wire, profile):
    args = {"query": "abc", "task": [{"quote": OPEN, "secret-key" * 500: "private"}]}
    gateway = Gateway([action(wire, "find_rows", args, f"bad-{i}") for i in range(3)])
    app = application(Annual(), gateway, MemorySaver(), wire, profile)
    answer = await send(app, OPEN, "retry")
    assert "v2:repair_limit" in answer["gaps"] and not answer["citations"]
    assert len(gateway.history) == 3
    for messages in gateway.history[1:]:
        hint = previous(messages)
        if profile == "refs":
            assert hint == {"status": "invalid", "code": "arguments_do_not_match_schema"}
        else:
            raw = messages[-1]["content"]
            assert hint["path"].startswith("task[0]") and len(raw) <= 600
            assert all(text not in raw for text in ["secret-key", "private", OPEN, "abc"])
