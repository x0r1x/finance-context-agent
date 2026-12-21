"""Accepted dates and actions must survive tools, answer verification and replay."""

import sys

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver

from tests.test_v2_admission import state
from tests.test_v2_scope_dialogue import (
    LABEL,
    YEARS,
    Annual,
    Gateway,
    action,
    application,
    finish,
    focus,
    previous,
    send,
)
from tests.test_v2_scope_sources import WEST, Regions


def block_language_parsers(monkeypatch):
    """Patch imported aliases too, including the select and answer adapters."""
    moved = {
        "interpret",
        "selection_evidence",
        "check_selection_intent",
        "split_restrictions",
        "annual_values",
        "all_years",
        "horizon_phase",
        "year_horizon",
        "requested_year_count",
        "requests_matches",
        "operations",
        "requests_horizon",
        "requests_series",
        "operand_periods",
        "ordered_roles",
        "check_distinct_requests",
        "waived_keys",
        "parameters",
        "date_constraints",
        "display_precision",
        "money_request",
    }

    def repeated(*args, **kwargs):
        pytest.fail("repeated interpretation after admission")

    for name, module in tuple(sys.modules.items()):
        if name.startswith("finance_context_agent.v2.") and module is not None:
            for field in moved.intersection(vars(module)):
                if callable(getattr(module, field)):
                    monkeypatch.setattr(module, field, repeated)


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("binary", [False, True])
async def test_find_read_compute_finish_share_one_accepted_instruction(monkeypatch, wire, binary):
    parser, saver, results = Annual(reverse=True), MemorySaver(), []
    question = (
        "Вычисли разность выручки с 2023 по 2027 в млн рублей."
        if binary
        else "Найди минимум за все годы. Исключи только 2025 год."
    )
    if binary:
        question = question.replace("выручки", f"по строке «{LABEL}»")

    def read(messages):
        [row] = previous(messages)["data"]["rows"]
        assert state(saver)["task"]["requirements"][0]["revision"]
        block_language_parsers(monkeypatch)
        return action(
            wire,
            "read_series",
            {"row_ref": row["ref"], "periods": ["2027", "2023"] if binary else YEARS[::-1]},
            "read",
        )

    def compute(messages):
        response = previous(messages)
        refs = response["data"]["refs"]
        args = {"scope": refs["scope_ref"]}
        if binary:
            cells = response["data"]["coverage"]["bound"]
            args["expr"] = {"sub": [cells["2027"], cells["2023"]]}
        else:
            [key] = focus(messages)["parameters"]
            args["select"] = [{"exclude": {"periods": key}}]
            args["expr"] = {"min": refs["series_ref"]}
        return action(wire, "compute", args, "calc")

    steps = [
        action(wire, "find_rows", {"query": LABEL}, "find"),
        read,
        compute,
        finish(wire, results),
    ]
    answer = await send(application(parser, Gateway(steps), saver, wire), question, "q")
    assert answer["satisfactory"], answer
    assert results[-1]["data"]["value"] == ("10000000" if binary else "90000000")
    assert {c["period_id"] for c in answer["citations"]} == (
        {"2023", "2027"} if binary else set(YEARS) - {"2025"}
    )
    restored = await send(application(parser, Gateway([]), saver, wire), question, "q")
    assert restored["citations"] == answer["citations"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "question",
    [
        "Дай весь ряд выручки с листа «Запад». Не используй 2042. Не показывай 2044.",
        'Show revenue for all years on sheet "Запад". Do not use 2042. Do not show 2044.',
    ],
)
async def test_read_only_permitted_inputs_and_hide_only_restricted_outputs(wire, question):
    requested, results = [], []

    class Observed(Regions):
        async def get_observations(self, job, **kwargs):
            requested.extend(kwargs["period_ids"])
            return await super().get_observations(job, **kwargs)

    args = dict(rows=[WEST], periods=["2041", "2043", "2044"])
    plan = [action(wire, "read_table", args, "read"), finish(wire, results)]
    app = application(Observed(), Gateway(plan), MemorySaver(), wire)
    answer = await send(app, question, "restrictions")
    assert set(requested) == {"2041", "2043", "2044"}
    assert answer["satisfactory"], (answer, results)
    assert {c["cell"] for c in answer["citations"]} == {"X18", "K18"}


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("units", [" в тысячах рублей", ""])
async def test_comparison_after_clarification_has_two_operands_and_no_pending_edit(wire, units):
    q = f"На сколько изменилась выручка за 2044 относительно 2041{units}? Сначала уточни лист."
    ask = action(wire, "clarify", dict(slot="sheet", question="Какой лист?"), "ask")
    read = action(wire, "read_table", dict(rows=[WEST], periods=["2041", "2044"]), "read")

    def compute(messages):
        [row] = previous(messages)["data"]["rows"]
        bound = row["coverage"]["bound"]
        return action(
            wire,
            "compute",
            dict(scope=row["refs"]["scope_ref"], expr={"sub": [bound["2044"], bound["2041"]]}),
            "calc",
        )

    results, saver = [], MemorySaver()
    model = Gateway([ask, read, compute, finish(wire, results), finish(wire, [])])
    app = application(Regions(), model, saver, wire)
    assert (await send(app, q, "ask"))["awaiting_user"]
    assert not state(saver)["memory"].get("pending_selection")
    answer = await send(app, "На листе «Запад».", "compare")
    if not units:
        # "Change" alone leaves absolute vs. relative change open.
        assert not answer["satisfactory"] and not answer["citations"]
        return
    assert answer["satisfactory"], (answer, results)
    assert [(c["period_id"], c["value"]) for c in answer["citations"]] == [
        ("2044", "28"),
        ("2041", "34"),
    ]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "q",
    [
        "Покажи только годы, когда рентабельность выше 30%.",
        "Show only years with profitability above 30%.",
        "Дай весь ряд. Исключи 2021 год.",
        "Дай весь ряд. Исключи 2023–2027.",
        "Убери первые шесть прогнозных лет. Покажи ряд.",
    ],
)
async def test_unsatisfied_selection_never_certifies_an_unfiltered_page(wire, q):
    parser = Annual()
    label = "Рентабельность"
    parser.rows[0]["label"] = label
    for point, value in zip(parser.obs, ["0.1", "0.6", "0.8", "0.3", "0.02"], strict=True):
        point.update(label=label, value=value, unit={"kind": "ratio"}, scale_factor=1)
    args = dict(rows=[dict(sheet="Баланс", label=label)], periods=YEARS)
    done = finish(wire, [])
    app = application(
        parser,
        Gateway([action(wire, "read_table", args, "read"), done, done, done]),
        MemorySaver(),
        wire,
    )
    result = await send(app, q, "unfulfilled")
    assert not result["satisfactory"] and not result["citations"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("change", ["as_saved", "task", "fact"])
async def test_saved_finish_is_valid_only_for_the_same_accepted_task_and_facts(wire, change):
    class Pause(Gateway):
        async def complete(self, *, messages, tools=None):
            if "Независимо проверь" in messages[0]["content"]:
                raise RuntimeError("simulated interruption before verification")
            return await super().complete(messages=messages, tools=tools)

    class Checkpoint(MemorySaver):
        resume = False

        async def aget_tuple(self, config):
            record = await super().aget_tuple(config)
            if self.resume and record:
                values = record.checkpoint["channel_values"]
                if values.get("outcome") == "verify":
                    if change == "task":
                        values["task"]["requirements"][0]["revision"] = "req_" + "0" * 24
                    if change == "fact":
                        proof = values["call"]["args"]["parts"][0]["refs"][0]
                        values["facts"][proof]["citations"][0]["cell"] = "A2"
            return record

    question = "Покажи выручку за все годы с листа «Запад»."
    args = dict(rows=[WEST], periods=["2041", "2042", "2043", "2044"])
    saver, parser = Checkpoint(), Regions()
    model = Pause([action(wire, "read_table", args, "read"), finish(wire, [])])
    with pytest.raises((httpx.HTTPStatusError, RuntimeError)):
        await send(application(parser, model, saver, wire), question, "resume")
    assert state(saver)["outcome"] == "verify"
    saver.resume = True
    result = await send(application(parser, Gateway([]), saver, wire), question, "resume")
    assert result["satisfactory"] == (change == "as_saved"), result
    if change != "as_saved":
        assert not result["citations"] and "v2:unverified_saved_task" in result["gaps"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("amount", [15, 20])
async def test_literal_row_number_is_not_a_year_or_a_threshold(wire, amount):
    parser = Annual()
    row = "НДС 20%" if wire == "native" else "VAT 20%"
    q = (
        f"Покажи весь ряд по строке «НДС {amount}%»."
        if wire == "native"
        else f'Show the full series for row "VAT {amount}%".'
    )
    for source in [*parser.rows, *parser.obs]:
        source["label"] = row
    args = dict(rows=[dict(sheet="Баланс", label=row)], periods=YEARS)
    done = finish(wire, [])
    app = application(
        parser,
        Gateway([action(wire, "read_table", args, "read"), done, done, done]),
        MemorySaver(),
        wire,
    )
    result = await send(app, q, "title")
    assert result["satisfactory"] == (amount == 20)
    assert [c["label"] for c in result["citations"]] == ([row] * 5 if amount == 20 else [])


@pytest.mark.parametrize("period", ["2027", "2026", None])
async def test_table_can_share_only_a_single_attested_date(period):
    from finance_context_agent.v2.admission import Interpreted, admit
    from finance_context_agent.v2.tools.data_contract import Subject
    from tests.test_v2_task_scope import context

    class Task(Interpreted):
        task: list[Subject]

    first, second = "А на конец 2027", "и остаток денежных средств?"
    q = f"{first} {second}"
    periods = {"periods": [period]} if period else {}
    call = Task(task=[Subject(quote=first, periods=["2027"]), Subject(quote=second, **periods)])
    req = admit(context(Annual(), q), call)["requirements"][1]
    assert req["explicit"]["years"] == ["2027"]
    assert req["conditions"][0]["value"] == ["2027"]
    assert req["shared_from"] == 1


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("lose", [True, False])
async def test_each_literal_row_needs_a_witness_even_in_one_part(wire, lose):
    parser = Annual(reverse=wire == "json")
    names = ["Выручка", "Прибыль"] if wire == "native" else ["Revenue", "Profit"]
    q = (
        "Покажи строку «Выручка» и строку «Прибыль» за 2026 год."
        if wire == "native"
        else 'Show row "Revenue" and row "Profit" for 2026.'
    )
    parser.rows[0]["label"] = names[0]
    parser.rows.append({**parser.rows[0], "row_key": "another", "label": names[1]})
    for item in parser.obs:
        item["label"] = names[0]
    headers, catalog = await parser.get_axes("b1")
    from unittest.mock import AsyncMock

    parser.get_axes = AsyncMock(return_value=(headers, catalog))
    parser.obs.extend(
        [
            {
                **p,
                "row_key": "another",
                "label": names[1],
                "value": "18",
                "source": {**p["source"], "cell": p["source"]["cell"][0] + "75"},
            }
            for p in parser.obs
        ]
    )
    args = dict(rows=[dict(sheet="Баланс", label=n) for n in names], periods=["2026"])

    def complete(messages):
        refs = previous(messages).get("fact_refs", [])
        assert len(refs) == 2
        return action(
            wire, "finish", dict(parts=[dict(quote=q, refs=refs[:1] if lose else refs)]), "done"
        )

    done = finish(wire, [])
    app = application(
        parser,
        Gateway([action(wire, "read_table", args, "read"), complete, done, done]),
        MemorySaver(),
        wire,
    )
    result = await send(app, q, "rows")
    assert result["satisfactory"] != lose, result
    if not lose:
        assert {c["label"] for c in result["citations"]} == set(names)


@pytest.mark.parametrize(
    "first, second",
    [
        ("Покажи выручку за 2040 год", "и прибыль за предыдущий год."),
        ("Покажи выручку за 2040 год", "и прибыль за следующий год."),
        ("Покажи выручку за 2040 год", "и прибыль годом раньше."),
        ("Покажи выручку за 2040 год", "и прибыль годом позже."),
        ("Show revenue for 2040", "and profit for the previous year."),
        ("Show revenue for 2040", "and profit for the next year."),
    ],
)
def test_unbound_calendar_phrase_cannot_silently_inherit_another_date(first, second):
    from finance_context_agent.v2.admission import admit
    from finance_context_agent.v2.runtime import configured_tools
    from tests.test_v2_task_scope import context

    q = f"{first} {second}"
    ctx = context(Regions(), q)
    parts = [dict(quote=t, periods=["2040"]) for t in (first, second)]
    args = dict(query=WEST["label"], task=parts)
    schema, _ = configured_tools(scoped=True).specs["find_rows"]
    a, b = admit(ctx, schema.model_validate(args))["requirements"]
    assert a["explicit"]["years"] == ["2040"]
    assert "shared_from" not in b and "selection" in b["unresolved"]


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_end_date_can_reference_a_verified_year_key_for_each_row(wire):
    q = "Покажи выручку на 2024-12-31." if wire == "native" else "Show revenue on 2024-12-31."
    parser = Annual(reverse=wire == "json")
    label = "Выручка" if wire == "native" else "Revenue"
    for row in [*parser.rows, *parser.obs]:
        row["label"] = label
    args = dict(rows=[dict(sheet="Баланс", label=label)], periods=["2024"])
    done = finish(wire, [])
    res = await send(
        application(
            parser,
            Gateway([action(wire, "read_table", args, "read"), done, done]),
            MemorySaver(),
            wire,
        ),
        q,
        "asof",
    )
    assert res["satisfactory"], res
    assert [(c["period_id"], c["cell"]) for c in res["citations"]] == [
        ("2024", parser.cells["2024"])
    ]


def test_annual_alias_requires_the_interval_and_a_unique_endpoint_on_the_axis():
    from finance_context_agent.v2.tools.data_contract import Gap
    from finance_context_agent.v2.tools.scope_select import _period_keys

    year, end = "2041", "2041-12-31"
    axis = {year: {"end_date": end}}
    assert _period_keys(axis, axis, [end])[year] == year
    axis[year]["start_date"] = "2041-10-01"
    assert _period_keys(axis, axis, [end])[year] == year
    axis[year]["start_date"] = "2041-01-01"
    assert _period_keys(axis, axis, [end])[year] == end
    axis["2041Q4"] = {"start_date": "2041-10-01", "end_date": end}
    with pytest.raises(Gap, match="неоднозначно"):
        _period_keys(axis, [year], [end])
